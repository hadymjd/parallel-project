#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h> 
#include <mpi.h>     
#include <windows.h> 

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h" 

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h" 

#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 640
#define PIXELS_PER_IMAGE (IMAGE_WIDTH * IMAGE_HEIGHT)
#define NUM_IMAGES 700 
#define MAX_PATH_LEN 512
#define KERNEL_SIZE 7
#define KERNEL_OFFSET (KERNEL_SIZE / 2) 


int g_rank; // Current process ID
int g_size; // Total number of processes


int get_image_paths_windows(const char *dir_path, char **file_list) {
    WIN32_FIND_DATAA findFileData;
    HANDLE hFind = INVALID_HANDLE_VALUE;
    
    char search_path[MAX_PATH_LEN];
    snprintf(search_path, MAX_PATH_LEN, "%s\\*.*", dir_path);

    int count = 0;
    
    hFind = FindFirstFileA(search_path, &findFileData);

    if (hFind == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "Rank 0 Error: Directory not found or inaccessible: %s\n", dir_path);
        return 0;
    }

    do {
        if (strcmp(findFileData.cFileName, ".") != 0 && strcmp(findFileData.cFileName, "..") != 0) {
            
            if (!(findFileData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                
                char *file_name = findFileData.cFileName;
                
                if (strstr(file_name, ".png") != NULL || strstr(file_name, ".jpg") != NULL) {
                    
                    if (count < NUM_IMAGES) {
                        char *full_path = (char *)malloc(MAX_PATH_LEN * sizeof(char));
                        snprintf(full_path, MAX_PATH_LEN, "%s\\%s", dir_path, file_name);
                        file_list[count] = full_path;
                        count++;
                    } else {
                        break; 
                    }
                }
            }
        }
    } while (FindNextFileA(hFind, &findFileData) != 0);

    FindClose(hFind);
    return count;
}


int load_dataset_sequentially(char **file_paths, int num_images, unsigned char *master_array) {
    size_t current_offset_index = 0; 
    int loaded_images = 0;
    
    printf("Rank 0: Starting to load %d images...\n", num_images);

    for (int i = 0; i < num_images; i++) {
        char *path = file_paths[i];
        int w, h, channels;
        // Load the image as grayscale (1 channel)
        unsigned char *image_data = stbi_load(path, &w, &h, &channels, 1);
        
        if (image_data == NULL) {
            fprintf(stderr, "Rank 0 Error loading image %s\n", path);
            continue;
        }

        if (w != IMAGE_WIDTH || h != IMAGE_HEIGHT) {
            fprintf(stderr, "Rank 0 Warning: Image %s has wrong dimensions (%dx%d). Skipping.\n", path, w, h);
            stbi_image_free(image_data);
            continue;
        }

        // Concatenate: Copy pixel data into the master array
        size_t data_size = (size_t)w * h * sizeof(unsigned char);
        memcpy(master_array + current_offset_index, image_data, data_size);
        current_offset_index += (w * h);
        loaded_images++;
        
        stbi_image_free(image_data);
    }

    printf("Rank 0: Successfully loaded %d images into a single array.\n", loaded_images);
    return loaded_images;
}

// GAUSSIAN KERNEL GENERATION (Sequential Utility)
void generate_gaussian_kernel(float *kernel) {
    float sum_of_weights = 0.0f;
    float sigma = 1.0f; 
    int offset = KERNEL_SIZE / 2;

    for (int r = 0; r < KERNEL_SIZE; r++) {
        for (int c = 0; c < KERNEL_SIZE; c++) {
            int x = c - offset;
            int y = r - offset;
            
            float value = expf(- (float)(x * x + y * y) / (2.0f * sigma * sigma));
            
            kernel[r * KERNEL_SIZE + c] = value;
            sum_of_weights += value;
        }
    }

    // Normalize the kernel
    if (sum_of_weights > 0) {
        for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; i++) {
            kernel[i] /= sum_of_weights;
        }
    }
}


// CORE CONVOLUTION FUNCTION (Used by all Ranks)
void perform_convolution_local(unsigned char *input, unsigned char *output, float *kernel, int start_image, int end_image, int total_images) {
    
    // Iterate only over the assigned image range [start_image, end_image)
    for (int img = start_image; img < end_image; img++) {
        
        // Calculate the starting position in the local array for this image
        size_t image_start_index = (size_t)(img - start_image) * PIXELS_PER_IMAGE;

        // Loop over the inner region where the kernel fits
        for (int r = KERNEL_OFFSET; r < IMAGE_HEIGHT - KERNEL_OFFSET; r++) {
            for (int c = KERNEL_OFFSET; c < IMAGE_WIDTH - KERNEL_OFFSET; c++) {
                
                size_t center_index = image_start_index + (size_t)r * IMAGE_WIDTH + c;

                float sum = 0.0f;
                
                // Inner loops: Apply the Kernel
                for (int k_r = -KERNEL_OFFSET; k_r <= KERNEL_OFFSET; k_r++) {
                    for (int k_c = -KERNEL_OFFSET; k_c <= KERNEL_OFFSET; k_c++) {
                        
                        // Index of the neighbor pixel in the input array (local offset)
                        size_t neighbor_index = image_start_index + (size_t)(r + k_r) * IMAGE_WIDTH + (c + k_c);
                        int kernel_index = (k_r + KERNEL_OFFSET) * KERNEL_SIZE + (k_c + KERNEL_OFFSET);

                        sum += ((float)input[neighbor_index] * kernel[kernel_index]);
                    }
                }
                
                // Clamp and Store Result
                unsigned char clamped_value;
                if (sum < 0.0f) { clamped_value = 0; } 
                else if (sum > 255.0f) { clamped_value = 255; } 
                else { clamped_value = (unsigned char)sum; }
                
                output[center_index] = clamped_value;
            }
        }
    }
}



int main(int argc, char** argv) {
    // MPI Initialization
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    // --- Variables common to all ranks ---
    unsigned char *global_input_data = NULL; // Only fully allocated on Rank 0
    unsigned char *global_output_data = NULL; // Only fully allocated on Rank 0
    float kernel[KERNEL_SIZE * KERNEL_SIZE];
    int actual_num_images = 0;

    // Use OpenMP's timer for precise parallel timing across nodes
    double start_time = 0.0, end_time = 0.0; 
    
    // MPI Status variable for communications
    MPI_Status status;

    if (g_rank == 0) {
        
        const char *image_directory = "C:\\Users\\USP\\Documents\\Parallel Project\\Images";
        
        generate_gaussian_kernel(kernel);
        printf("Rank 0: 7x7 Gaussian Kernel generated.\n");

        char *file_paths[NUM_IMAGES]; 
        int num_files_found = get_image_paths_windows(image_directory, file_paths);
        
        // Allocate global memory for I/O and data centralization
        global_input_data = (unsigned char *)malloc(NUM_IMAGES * PIXELS_PER_IMAGE * sizeof(unsigned char));
        global_output_data = (unsigned char *)malloc(NUM_IMAGES * PIXELS_PER_IMAGE * sizeof(unsigned char));

        if (!global_input_data || !global_output_data) {
             fprintf(stderr, "Rank 0: Global memory allocation failed.\n");
             MPI_Abort(MPI_COMM_WORLD, 1);
        }

        actual_num_images = load_dataset_sequentially(file_paths, num_files_found, global_input_data);

        if (actual_num_images == 0) {
            fprintf(stderr, "Rank 0: No images loaded. Aborting.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        
        // Copy the entire input to output to handle boundary pixels sequentially
        memcpy(global_output_data, global_input_data, (size_t)actual_num_images * PIXELS_PER_IMAGE * sizeof(unsigned char));
                
        // Broadcast the actual number of images to all processes
        MPI_Bcast(&actual_num_images, 1, MPI_INT, 0, MPI_COMM_WORLD);
        
        // Broadcast the kernel (49 floats) to all processes
        MPI_Bcast(kernel, KERNEL_SIZE * KERNEL_SIZE, MPI_FLOAT, 0, MPI_COMM_WORLD);

        // Calculate chunk sizes based on the number of processes
        int base_images_per_proc = actual_num_images / g_size;
        int remainder = actual_num_images % g_size;
        
        // Start parallel timing
        start_time = MPI_Wtime();

        // Scatter Data to Workers (Ranks 1 to N-1)
        int current_image_start = base_images_per_proc; // Rank 0's start is 0, so others start after
        int local_image_count_rank_0 = base_images_per_proc + (g_rank < remainder ? 1 : 0);

        printf("Rank 0: Distributing workload of %d images among %d processes...\n", actual_num_images, g_size);

        for (int i = 1; i < g_size; i++) {
            // Calculate size for worker 'i'
            int local_image_count = base_images_per_proc + (i < remainder ? 1 : 0);
            size_t send_size = (size_t)local_image_count * PIXELS_PER_IMAGE;

            // Send the images
            MPI_Send(global_input_data + (current_image_start * PIXELS_PER_IMAGE), 
                     (int)send_size, 
                     MPI_UNSIGNED_CHAR, 
                     i, 
                     1, // Tag 1: Data
                     MPI_COMM_WORLD);

            // Send the image count (metadata)
            MPI_Send(&local_image_count, 
                     1, 
                     MPI_INT, 
                     i, 
                     2, // Tag 2: Count
                     MPI_COMM_WORLD);

            current_image_start += local_image_count;
        }

        // Rank 0 Processes its Own Chunk
        printf("Rank 0: Processing its local chunk of %d images...\n", local_image_count_rank_0);
        
        perform_convolution_local(global_input_data, 
                                  global_output_data, 
                                  kernel, 
                                  0, // Start image 0 (local and global)
                                  local_image_count_rank_0, // End image (local)
                                  local_image_count_rank_0); // Total images in this local run

        // Rank 0 Collects Results
        current_image_start = local_image_count_rank_0; // Start collecting where distribution ended

        for (int i = 1; i < g_size; i++) {
            // Calculate size for worker 'i' again (must match send)
            int local_image_count = base_images_per_proc + (i < remainder ? 1 : 0);
            size_t recv_size = (size_t)local_image_count * PIXELS_PER_IMAGE;

            // Receive the results directly into the correct offset of the global output array
            MPI_Recv(global_output_data + (current_image_start * PIXELS_PER_IMAGE), 
                     (int)recv_size, 
                     MPI_UNSIGNED_CHAR, 
                     i, 
                     3, // Tag 3: Result
                     MPI_COMM_WORLD, 
                     &status);

            current_image_start += local_image_count;
        }

        // Stop parallel timing
        end_time = MPI_Wtime();
        double runtime_seconds = end_time - start_time;

        // Final Reporting and Cleanup
        printf("\n--- MPI DISTRIBUTED CONVOLUTION (%d Processes) ---\n", g_size);
        printf("Total Images Processed: %d\n", actual_num_images);
        printf("MPI PURE Parallel Runtime (T_parallel): %.4f seconds\n", runtime_seconds);

        // Cleanup
        free(global_input_data);
        free(global_output_data);
        for (int i = 0; i < num_files_found; i++) {
            if (file_paths[i] != NULL) free(file_paths[i]);
        }

    } 
    
    else {
        
        // Receive Broadcasts (Metadata and Kernel)
        MPI_Bcast(&actual_num_images, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(kernel, KERNEL_SIZE * KERNEL_SIZE, MPI_FLOAT, 0, MPI_COMM_WORLD);

        // Receive Workload Size
        int local_image_count = 0;
        MPI_Recv(&local_image_count, 
                 1, 
                 MPI_INT, 
                 0, 
                 2, // Tag 2: Count
                 MPI_COMM_WORLD, 
                 &status);

        size_t local_data_size = (size_t)local_image_count * PIXELS_PER_IMAGE;
        unsigned char *local_input_data = (unsigned char *)malloc(local_data_size * sizeof(unsigned char));
        unsigned char *local_output_data = (unsigned char *)malloc(local_data_size * sizeof(unsigned char));

        if (!local_input_data || !local_output_data) {
             fprintf(stderr, "Rank %d: Local memory allocation failed.\n", g_rank);
             MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Receive Image Data
        MPI_Recv(local_input_data, 
                 (int)local_data_size, 
                 MPI_UNSIGNED_CHAR, 
                 0, 
                 1, // Tag 1: Data
                 MPI_COMM_WORLD, 
                 &status);
        
        // Copy the entire input to output to handle boundary pixels sequentially
        memcpy(local_output_data, local_input_data, local_data_size * sizeof(unsigned char));

        // Perform Local Convolution
        printf("Rank %d: Starting convolution on %d images...\n", g_rank, local_image_count);

        perform_convolution_local(local_input_data, 
                                  local_output_data, 
                                  kernel, 
                                  0, // Start image 0 (local index)
                                  local_image_count, // End image (local index)
                                  local_image_count);
        
        // Send Results Back to Master (Rank 0)
        MPI_Send(local_output_data, 
                 (int)local_data_size, 
                 MPI_UNSIGNED_CHAR, 
                 0, 
                 3, // Tag 3: Result
                 MPI_COMM_WORLD);
        
        // Cleanup
        free(local_input_data);
        free(local_output_data);
    }
    
    // Finalize MPI environment
    MPI_Finalize();
    return 0;
}