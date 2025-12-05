#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h> 
#include <time.h>   
#include <omp.h> 

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h" 

#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 640
#define PIXELS_PER_IMAGE (IMAGE_WIDTH * IMAGE_HEIGHT)
#define NUM_IMAGES 700 
#define MAX_PATH_LEN 512
#define TOTAL_PIXELS (PIXELS_PER_IMAGE * NUM_IMAGES)

#define KERNEL_SIZE 7
#define KERNEL_OFFSET (KERNEL_SIZE / 2) 

int get_image_paths_windows(const char *dir_path, char **file_list) {
    WIN32_FIND_DATAA findFileData;
    HANDLE hFind = INVALID_HANDLE_VALUE;
    
    char search_path[MAX_PATH_LEN];
    snprintf(search_path, MAX_PATH_LEN, "%s\\*.*", dir_path);

    int count = 0;
    
    hFind = FindFirstFileA(search_path, &findFileData);

    if (hFind == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "Error: Directory not found or inaccessible: %s\n", dir_path);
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
    
    printf("Starting to load %d images...\n", num_images);

    for (int i = 0; i < num_images; i++) {
        char *path = file_paths[i];
        int w, h, channels;
        unsigned char *image_data = stbi_load(path, &w, &h, &channels, 1);
        
        if (image_data == NULL) {
            fprintf(stderr, "Error loading image %s\n", path);
            continue;
        }

        if (w != IMAGE_WIDTH || h != IMAGE_HEIGHT) {
            fprintf(stderr, "Warning: Image %s has wrong dimensions (%dx%d). Skipping.\n", path, w, h);
            stbi_image_free(image_data);
            continue;
        }

        // Concatenate: Copy pixel data into the master array
        size_t data_size = (size_t)w * h * sizeof(unsigned char);
        memcpy(master_array + current_offset_index, image_data, data_size);
        current_offset_index += (w * h);
        loaded_images++;
        
        stbi_image_free(image_data);
        free(file_paths[i]); 
    }

    printf("Successfully loaded %d images into a single array.\n", loaded_images);
    return loaded_images;
}


// CORE PARALLEL CONVOLUTION FUNCTION (OPENMP)

void openmp_convolution(unsigned char *input, unsigned char *output, float *kernel, int actual_num_images, int num_threads) {
    
    // Set the desired number of threads for this run
    omp_set_num_threads(num_threads);
    
    // Calculate the total number of pixels we need to process (excluding borders)
    int valid_cols = IMAGE_WIDTH - 2 * KERNEL_OFFSET;
    int valid_rows = IMAGE_HEIGHT - 2 * KERNEL_OFFSET;
    size_t total_work_pixels = (size_t)actual_num_images * valid_rows * valid_cols;
    
    // OPENMP PARALLELIZATION 
    
    #pragma omp parallel for schedule(static)
    for (size_t work_idx = 0; work_idx < total_work_pixels; work_idx++) {        
        // Calculate the work index relative to one image
        size_t pixel_work_idx = work_idx % (valid_rows * valid_cols);
        size_t img = work_idx / (valid_rows * valid_cols);
        
        // Convert the image-relative index back to row/col, adjusted for the border offset
        int r = (pixel_work_idx / valid_cols) + KERNEL_OFFSET;
        int c = (pixel_work_idx % valid_cols) + KERNEL_OFFSET;

        // Calculate indices
        
        size_t image_start_index = (size_t)img * PIXELS_PER_IMAGE;
        size_t center_index = image_start_index + (size_t)r * IMAGE_WIDTH + c;

        float sum = 0.0f;
        
        // Inner loops: Apply the Kernel (Sequential inside the thread)
        for (int k_r = -KERNEL_OFFSET; k_r <= KERNEL_OFFSET; k_r++) {
            for (int k_c = -KERNEL_OFFSET; k_c <= KERNEL_OFFSET; k_c++) {
                
                size_t neighbor_index = image_start_index + (size_t)(r + k_r) * IMAGE_WIDTH + (c + k_c);
                int kernel_index = (k_r + KERNEL_OFFSET) * KERNEL_SIZE + (k_c + KERNEL_OFFSET);

                sum += ((float)input[neighbor_index] * kernel[kernel_index]);
            }
        }
        
        // Clamp and Store Result
        unsigned char clamped_value;
        if (sum < 0.0f) {
            clamped_value = 0;
        } else if (sum > 255.0f) {
            clamped_value = 255;
        } else {
            clamped_value = (unsigned char)sum;
        }
        
        output[center_index] = clamped_value;

    }
    
    for (int img = 0; img < actual_num_images; img++) {
        size_t img_start = (size_t)img * PIXELS_PER_IMAGE;
        memcpy(output + img_start, input + img_start, PIXELS_PER_IMAGE * sizeof(unsigned char));
    }

}

int main() {
    const char *image_directory = "C:\\Users\\USP\\Documents\\Parallel Project\\Images";
    
    int num_threads_to_test = 8; 
    
    char *file_paths[NUM_IMAGES]; 
    unsigned char *input_data = (unsigned char *)malloc(TOTAL_PIXELS * sizeof(unsigned char));
    unsigned char *output_data = (unsigned char *)malloc(TOTAL_PIXELS * sizeof(unsigned char));
    
    float *kernel = (float *)malloc(KERNEL_SIZE * KERNEL_SIZE * sizeof(float));
    float kernel_value = 1.0f / (KERNEL_SIZE * KERNEL_SIZE);
    for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; i++) {
        kernel[i] = kernel_value; 
    }
    
    if (!input_data || !output_data || !kernel) {
        fprintf(stderr, "Memory allocation failed.\n");
        return 1;
    }
    
    // List Files and Load Data
    int num_files_found = get_image_paths_windows(image_directory, file_paths);
    int actual_num_images = load_dataset_sequentially(file_paths, num_files_found, input_data);

    if (actual_num_images == 0) {
        fprintf(stderr, "No images loaded. Exiting.\n");
        return 1;
    }

    // Run and Time the OpenMP Convolution
    printf("\n--- OPENMP CONVOLUTION (%d Threads) ---\n", num_threads_to_test);
    printf("Starting OpenMP Convolution on %d pixels...\n", TOTAL_PIXELS);
    
    // Use OpenMP's own timer for best precision in parallel code
    double start_time = omp_get_wtime();
    
    openmp_convolution(input_data, output_data, kernel, actual_num_images, num_threads_to_test);
    
    double end_time = omp_get_wtime();
    
    double runtime_seconds = end_time - start_time;
    
    // Reporting and Verification
    printf("OpenMP Runtime (T_parallel): %.4f seconds\n", runtime_seconds);
    
    // --- Cleanup ---
    free(input_data);
    free(output_data);
    free(kernel);
    // Free any remaining allocated file paths
    for (int i = 0; i < num_files_found; i++) {
        if (file_paths[i] != NULL) free(file_paths[i]);
    }
    
    return 0;
}