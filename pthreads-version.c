#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h> 
#include <pthread.h> 
#include <math.h>   

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h" 

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h" 

#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 640
#define PIXELS_PER_IMAGE (IMAGE_WIDTH * IMAGE_HEIGHT)
#define NUM_IMAGES 700 
#define MAX_PATH_LEN 512
#define TOTAL_PIXELS (PIXELS_PER_IMAGE * NUM_IMAGES)

#define KERNEL_SIZE 7
#define KERNEL_OFFSET (KERNEL_SIZE / 2) // 3 for a 7x7 kernel


unsigned char *g_input_data = NULL;
unsigned char *g_output_data = NULL;
float *g_kernel = NULL;
int g_actual_num_images = 0;


// Structure to pass arguments to each thread
typedef struct {
    size_t start_pixel_work_idx; 
    size_t end_pixel_work_idx;   
} ThreadArgs;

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
                
                if (strstr(file_name, ".jpg") != NULL) {
                    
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
        // Load the image as grayscale (1 channel)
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
    }

    printf("Successfully loaded %d images into a single array.\n", loaded_images);
    return loaded_images;
}

//The worker function executed by each Pthread
void *pthread_convolution_worker(void *arg) {
    ThreadArgs *args = (ThreadArgs *)arg;
    size_t start_work_idx = args->start_pixel_work_idx;
    size_t end_work_idx = args->end_pixel_work_idx;

    // Pre-calculate constants for efficiency
    int valid_cols = IMAGE_WIDTH - 2 * KERNEL_OFFSET;
    size_t valid_pixels_per_image = (size_t)(IMAGE_HEIGHT - 2 * KERNEL_OFFSET) * valid_cols;
    
    // Each thread processes its assigned chunk of the work index
    for (size_t work_idx = start_work_idx; work_idx < end_work_idx; work_idx++) {
        
        // De-linearize the index to find (img, r, c)
        size_t pixel_work_idx = work_idx % valid_pixels_per_image;
        size_t img = work_idx / valid_pixels_per_image;
        
        int r = (pixel_work_idx / valid_cols) + KERNEL_OFFSET;
        int c = (pixel_work_idx % valid_cols) + KERNEL_OFFSET;

        // Calculate indices
        size_t image_start_index = (size_t)img * PIXELS_PER_IMAGE;
        size_t center_index = image_start_index + (size_t)r * IMAGE_WIDTH + c;

        float sum = 0.0f;
        
        // Inner loops: Apply the Kernel
        for (int k_r = -KERNEL_OFFSET; k_r <= KERNEL_OFFSET; k_r++) {
            for (int k_c = -KERNEL_OFFSET; k_c <= KERNEL_OFFSET; k_c++) {
                
                size_t neighbor_index = image_start_index + (size_t)(r + k_r) * IMAGE_WIDTH + (c + k_c);
                int kernel_index = (k_r + KERNEL_OFFSET) * KERNEL_SIZE + (k_c + KERNEL_OFFSET);

                sum += ((float)g_input_data[neighbor_index] * g_kernel[kernel_index]);
            }
        }
        
        // Clamp and Store Result
        unsigned char clamped_value;
        if (sum < 0.0f) { clamped_value = 0; } 
        else if (sum > 255.0f) { clamped_value = 255; } 
        else { clamped_value = (unsigned char)sum; }
        
        g_output_data[center_index] = clamped_value;
    }

    pthread_exit(NULL);
}


// PTHREADS MANAGEMENT FUNCTION

void pthreads_convolution(int num_threads) {
    
    // 1. Calculate Total Work
    int valid_rows = IMAGE_HEIGHT - 2 * KERNEL_OFFSET;
    int valid_cols = IMAGE_WIDTH - 2 * KERNEL_OFFSET;
    size_t total_work_pixels = (size_t)g_actual_num_images * valid_rows * valid_cols;
    
    size_t chunk_size = total_work_pixels / num_threads;
    
    // 2. Thread Creation and Argument Setup
    pthread_t threads[num_threads];
    ThreadArgs args[num_threads];
    
    printf("Launching %d threads...\n", num_threads);

    for (int i = 0; i < num_threads; i++) {
        args[i].start_pixel_work_idx = i * chunk_size;
        
        // Last thread gets the remainder
        if (i == num_threads - 1) {
            args[i].end_pixel_work_idx = total_work_pixels;
        } else {
            args[i].end_pixel_work_idx = (i + 1) * chunk_size;
        }

        if (pthread_create(&threads[i], NULL, pthread_convolution_worker, &args[i]) != 0) {
            fprintf(stderr, "Error creating thread %d\n", i);
            return;
        }
    }
    
    // 3. Thread Joining (Synchronization)
    for (int i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }
    printf("All worker threads finished.\n");
    
    // 4. Boundary Handling
    // Copy the border pixels from input to output (3 pixels all around each image)
    for (int img = 0; img < g_actual_num_images; img++) {
        size_t img_start = (size_t)img * PIXELS_PER_IMAGE;
        
        // Copy the entire image block for simplicity, overwriting the calculated center
        memcpy(g_output_data + img_start, g_input_data + img_start, PIXELS_PER_IMAGE * sizeof(unsigned char));
    }
}

int main() {
    const char *image_directory = "C:\\Users\\USP\\Documents\\Parallel Project\\Images";
    
    int num_threads_to_test = 4; 
    
    // Setup and Allocation
    char *file_paths[NUM_IMAGES]; 
    g_input_data = (unsigned char *)malloc(TOTAL_PIXELS * sizeof(unsigned char));
    g_output_data = (unsigned char *)malloc(TOTAL_PIXELS * sizeof(unsigned char));
    g_kernel = (float *)malloc(KERNEL_SIZE * KERNEL_SIZE * sizeof(float));
    
    if (!g_input_data || !g_output_data || !g_kernel) {
        fprintf(stderr, "Memory allocation failed.\n");
        return 1;
    }

    // Gaussian Kernel Initialization
    float sum_of_weights = 0.0f;
    float sigma = 1.0f; 
    int offset = KERNEL_SIZE / 2;

    for (int r = 0; r < KERNEL_SIZE; r++) {
        for (int c = 0; c < KERNEL_SIZE; c++) {
            int x = c - offset;
            int y = r - offset;
            
            // Calculate the value using the Gaussian formula (un-normalized)
            float value = expf(- (float)(x * x + y * y) / (2.0f * sigma * sigma));
            
            // Store the value and track the sum
            g_kernel[r * KERNEL_SIZE + c] = value;
            sum_of_weights += value;
        }
    }

    // Normalize the kernel
    if (sum_of_weights > 0) {
        for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; i++) {
            g_kernel[i] /= sum_of_weights;
        }
    } else {
        fprintf(stderr, "Error: Sum of kernel weights is zero. Exiting.\n");
        return 1; 
    }
    printf("7x7 Gaussian Kernel successfully generated and normalized (Sigma=%.1f).\n", sigma);
    
    // List Files and Load Data (I/O)
    int num_files_found = get_image_paths_windows(image_directory, file_paths);
    g_actual_num_images = load_dataset_sequentially(file_paths, num_files_found, g_input_data);

    if (g_actual_num_images == 0) {
        fprintf(stderr, "No images loaded. Exiting.\n");
        return 1;
    }
    
    // Run and Time the Pthreads Convolution
    printf("\n--- PTHREADS CONVOLUTION (%d Threads) ---\n", num_threads_to_test);
    
    // Use the Windows high-resolution performance counter
    LARGE_INTEGER start_time, end_time, frequency;
    QueryPerformanceFrequency(&frequency);
    
    printf("Starting convolution timing...\n");
    QueryPerformanceCounter(&start_time);
    
    pthreads_convolution(num_threads_to_test);
    
    QueryPerformanceCounter(&end_time);
    
    double runtime_seconds = (double)(end_time.QuadPart - start_time.QuadPart) / frequency.QuadPart;
    
    // Reporting and Verification
    printf("Total Images Processed: %d\n", g_actual_num_images);
    printf("Pthreads Runtime (T_parallel): %.4f seconds\n", runtime_seconds);
    
    // --- Cleanup ---
    free(g_input_data);
    free(g_output_data);
    free(g_kernel);
    for (int i = 0; i < num_files_found; i++) {
        if (file_paths[i] != NULL) free(file_paths[i]);
    }
    
    return 0;
}