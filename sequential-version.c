#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <time.h> 

#define STB_IMAGE_IMPLEMENTATION
#include "./stb_image.h"

// DATASET CONSTANTS
#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 640
#define PIXELS_PER_IMAGE (IMAGE_WIDTH * IMAGE_HEIGHT)
#define MAX_NUM_IMAGES 700 
#define MAX_PATH_LEN 512
#define TOTAL_PIXELS (PIXELS_PER_IMAGE * MAX_NUM_IMAGES)

// CONVOLUTION CONSTANTS
#define KERNEL_SIZE 7
#define KERNEL_OFFSET (KERNEL_SIZE / 2) // 3 for a 7x7 kernel

int get_image_paths_windows(const char *dir_path, char **file_list) {
    WIN32_FIND_DATAA findFileData;
    HANDLE hFind = INVALID_HANDLE_VALUE;
    
    // Create the search pattern (e.g., "images\\*.*")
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
                    
                    if (count < MAX_NUM_IMAGES) {
                        // Allocate memory for the full path string
                        char *full_path = (char *)malloc(MAX_PATH_LEN * sizeof(char));
                        
                        // Construct the full path (e.g., "images\001.jpg")
                        snprintf(full_path, MAX_PATH_LEN, "%s\\%s", dir_path, file_name);
                        
                        file_list[count] = full_path;
                        count++;
                    } else {
                        break; // Reached max file limit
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

        // Critical Check: Ensure image size matches expected size
        if (w != IMAGE_WIDTH || h != IMAGE_HEIGHT) {
            fprintf(stderr, "Warning: Image %s has wrong dimensions (%dx%d). Skipping.\n", path, w, h);
            stbi_image_free(image_data);
            continue;
        }

        // Concatenate: Copy pixel data into the correct spot in the master array
        size_t data_size = (size_t)w * h * sizeof(unsigned char);
        memcpy(master_array + current_offset_index, image_data, data_size);
        
        // Update the offset for the next image
        current_offset_index += (w * h);
        loaded_images++;
        
        stbi_image_free(image_data);
        free(file_paths[i]); // Free the path string memory
    }

    printf("Successfully loaded %d images into a single array.\n", loaded_images);
    return loaded_images;
}

void sequential_convolution(unsigned char *input, unsigned char *output, float *kernel, int actual_num_images) {    
    for (int img = 0; img < actual_num_images; img++) {
        
        // Calculate the base index in the 1D array for this image
        size_t image_start_index = (size_t)img * PIXELS_PER_IMAGE;

        // Iterate over the output rows (r) and columns (c) and skip the KERNEL_OFFSET border pixels
        for (int r = KERNEL_OFFSET; r < IMAGE_HEIGHT - KERNEL_OFFSET; r++) {
            for (int c = KERNEL_OFFSET; c < IMAGE_WIDTH - KERNEL_OFFSET; c++) {
                
                float sum = 0.0f;
                
                // Calculate the 1D index of the central pixel
                size_t center_index = image_start_index + (size_t)r * IMAGE_WIDTH + c;

                // Inner loops: Apply the Kernel
                for (int k_r = -KERNEL_OFFSET; k_r <= KERNEL_OFFSET; k_r++) {
                    for (int k_c = -KERNEL_OFFSET; k_c <= KERNEL_OFFSET; k_c++) {
                        
                        // Find the index of the neighbor pixel in the Input array
                        size_t neighbor_index = image_start_index + (size_t)(r + k_r) * IMAGE_WIDTH + (c + k_c);
                        
                        // Find the index of the kernel value (mapping -3..3 to 0..6)
                        int kernel_index = (k_r + KERNEL_OFFSET) * KERNEL_SIZE + (k_c + KERNEL_OFFSET);

                        // Note: Pixel values must be cast to float for calculation
                        sum += ((float)input[neighbor_index] * kernel[kernel_index]);
                    }
                }
                
                // Clamp and store the result (ensuring result is between 0 and 255)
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
        }
    }
}

int main() {
    const char *image_directory = "C:\\Users\\USP\\Documents\\Parallel Project\\Images";
    
    char *file_paths[MAX_NUM_IMAGES]; // Array to hold the list of file paths
    
    // Allocate memory for the single, massive pixel arrays
    unsigned char *input_data = (unsigned char *)malloc(TOTAL_PIXELS * sizeof(unsigned char));
    unsigned char *output_data = (unsigned char *)malloc(TOTAL_PIXELS * sizeof(unsigned char));
    
    float *gaussian_kernel = (float *)malloc(KERNEL_SIZE * KERNEL_SIZE * sizeof(float));
    for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; i++) {
        gaussian_kernel[i] = 1.0f / (KERNEL_SIZE * KERNEL_SIZE);
    }
    
    if (!input_data || !output_data || !gaussian_kernel) {
        fprintf(stderr, "Memory allocation failed.\n");
        return 1;
    }
    
    int num_files_found = get_image_paths_windows(image_directory, file_paths);
    int actual_num_images = load_dataset_sequentially(file_paths, num_files_found, input_data);

    if (actual_num_images == 0) {
        fprintf(stderr, "No images loaded. Exiting.\n");
        return 1;
    }

    printf("Starting Sequential Convolution on %d pixels...\n", TOTAL_PIXELS);
    
    clock_t start_time = clock();
    
    sequential_convolution(input_data, output_data, gaussian_kernel, actual_num_images);
    
    clock_t end_time = clock();
    
    double runtime_seconds = (double)(end_time - start_time) / CLOCKS_PER_SEC;
    
    printf("\n--- SEQUENTIAL BASELINE RESULTS ---\n");
    printf("Total Images Processed: %d\n", actual_num_images);
    printf("Convolution Runtime (T_sequential): %.4f seconds\n", runtime_seconds);
    
    free(input_data);
    free(output_data);
    free(gaussian_kernel);

    // Free any remaining allocated file paths
    for (int i = 0; i < num_files_found; i++) {
        if (file_paths[i] != NULL) free(file_paths[i]);
    }
    
    return 0;
}