#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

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

// TILE_DIM should be a multiple of 32 for good occupancy and cover the kernel offset.
#define TILE_DIM 32 
#define BLOCK_ROWS 8 // Rows for the 2D grid of blocks
#define SHARED_SIZE (TILE_DIM + 2 * KERNEL_OFFSET)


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
    
    printf("Host: Starting to load %d images...\n", num_images);

    for (int i = 0; i < num_images; i++) {
        char *path = file_paths[i];
        int w, h, channels;
        unsigned char *image_data = stbi_load(path, &w, &h, &channels, 1);
        
        if (image_data == NULL || w != IMAGE_WIDTH || h != IMAGE_HEIGHT) {
            if (image_data) stbi_image_free(image_data);
            continue;
        }

        size_t data_size = (size_t)w * h * sizeof(unsigned char);
        memcpy(master_array + current_offset_index, image_data, data_size);
        current_offset_index += (w * h);
        loaded_images++;
        
        stbi_image_free(image_data);
    }
    printf("Host: Successfully loaded %d images into a single array.\n", loaded_images);
    return loaded_images;
}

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

    if (sum_of_weights > 0) {
        for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; i++) {
            kernel[i] /= sum_of_weights;
        }
    }
}


// --- KERNEL FUNCTION (GPU Device Code) ---

// __constant__ memory is fast, read-only cache for the kernel data.
__constant__ float d_kernel[KERNEL_SIZE * KERNEL_SIZE];


__global__ void convolution_kernel_tiled(const unsigned char *d_input, unsigned char *d_output, int num_images) {
    
    // Shared memory for input tile + halo (border regions)
    extern __shared__ unsigned char s_tile[];

    // Global thread index
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z; // Image index in the grid

    // Check bounds: stop if the thread is assigned to an image outside the actual range
    if (bz >= num_images) return;

    // --- 1. Global Coordinates for Output Pixel (P_out) ---
    // Output row (r) and column (c) within a single image
    const int c = bx * TILE_DIM + tx;
    const int r = by * TILE_DIM + ty;

    // Base address in global memory for the start of the current image
    const size_t image_base_idx = (size_t)bz * PIXELS_PER_IMAGE;

    // --- 2. Shared Memory Loading (Tiling + Halo) ---

    // Calculate start coordinates (r_in_tile, c_in_tile) in global memory 
    // that corresponds to the top-left corner of the shared memory buffer.
    const int r_in_tile = by * TILE_DIM - KERNEL_OFFSET + ty;
    const int c_in_tile = bx * TILE_DIM - KERNEL_OFFSET + tx;
    
    // Total pixels in shared memory (38x38 = 1444)
    const int total_shared_pixels = SHARED_SIZE * SHARED_SIZE;
    
    // Map 32x8 threads to load 1444 pixels (a few threads will load multiple pixels)
    // Coalesced access: threads access contiguous memory locations.
    for (int i = ty * TILE_DIM + tx; i < total_shared_pixels; i += (TILE_DIM * BLOCK_ROWS)) {
        
        // Calculate the relative coordinate (r_rel, c_rel) in shared memory
        const int s_r = i / SHARED_SIZE; 
        const int s_c = i % SHARED_SIZE; 
        
        // Calculate the corresponding global memory coordinate
        const int g_r = by * TILE_DIM - KERNEL_OFFSET + s_r;
        const int g_c = bx * TILE_DIM - KERNEL_OFFSET + s_c;
        
        // Global index in the input image
        const size_t g_idx = image_base_idx + (size_t)g_r * IMAGE_WIDTH + g_c;
        
        // Boundary Check (Clamping/Padding): If out of bounds, use 0 (black).
        unsigned char pixel_value = 0;
        if (g_r >= 0 && g_r < IMAGE_HEIGHT && g_c >= 0 && g_c < IMAGE_WIDTH) {
             pixel_value = d_input[g_idx];
        }

        // Write to shared memory (fast)
        s_tile[s_r * SHARED_SIZE + s_c] = pixel_value;
    }

    // Wait for all threads in the block to finish loading shared memory
    __syncthreads();


    // --- 3. Compute Convolution (Using Shared Memory) ---

    // Threads only compute if they correspond to a valid output pixel
    if (r < IMAGE_HEIGHT && c < IMAGE_WIDTH) {
        
        // The output calculation is only valid for pixels where the kernel fits fully.
        // The input image is padded with zeros in the shared memory loading stage.
        if (r >= KERNEL_OFFSET && r < IMAGE_HEIGHT - KERNEL_OFFSET && 
            c >= KERNEL_OFFSET && c < IMAGE_WIDTH - KERNEL_OFFSET) {
            
            float sum = 0.0f;

            // Convolution is calculated entirely from shared memory.
            for (int k_r = -KERNEL_OFFSET; k_r <= KERNEL_OFFSET; k_r++) {
                for (int k_c = -KERNEL_OFFSET; k_c <= KERNEL_OFFSET; k_c++) {
                    
                    // Relative coordinates in the shared memory tile (centered at P_out)
                    const int s_r_neighbor = (r - by * TILE_DIM) + KERNEL_OFFSET + k_r;
                    const int s_c_neighbor = (c - bx * TILE_DIM) + KERNEL_OFFSET + k_c;
                    
                    const int kernel_index = (k_r + KERNEL_OFFSET) * KERNEL_SIZE + (k_c + KERNEL_OFFSET);
                    
                    // Read from shared memory and constant memory (d_kernel)
                    sum += (float)s_tile[s_r_neighbor * SHARED_SIZE + s_c_neighbor] * d_kernel[kernel_index];
                }
            }

            // Clamp and Store Result to Global Output
            unsigned char clamped_value;
            if (sum < 0.0f) { clamped_value = 0; } 
            else if (sum > 255.0f) { clamped_value = 255; } 
            else { clamped_value = (unsigned char)sum; }
            
            d_output[image_base_idx + (size_t)r * IMAGE_WIDTH + c] = clamped_value;
        }
    }
}


// --- HOST MAIN FUNCTION (CPU Code) ---
int main(int argc, char** argv) {
    
    // --- 0. Host Setup and Data Loading (CPU) ---
    float h_kernel[KERNEL_SIZE * KERNEL_SIZE];
    generate_gaussian_kernel(h_kernel);
    printf("Host: 7x7 Gaussian Kernel generated.\n");

    const char *image_directory = "C:\\Users\\USP\\Documents\\Parallel Project\\Images";
    
    char *file_paths[NUM_IMAGES]; 
    
    int num_files_found = get_image_paths_windows(image_directory, file_paths);
    int num_files_found = 700; // Placeholder for compilation
    
    // Allocate Host Memory
    const size_t host_data_size = (size_t)NUM_IMAGES * PIXELS_PER_IMAGE * sizeof(unsigned char);
    unsigned char *h_input_data = (unsigned char *)malloc(host_data_size);
    unsigned char *h_output_data = (unsigned char *)malloc(host_data_size);
    
    if (!h_input_data || !h_output_data) {
        fprintf(stderr, "Host: Memory allocation failed.\n");
        return 1;
    }

    // Load Data
    int actual_num_images = load_dataset_sequentially(file_paths, num_files_found, h_input_data);
    
    // Placeholder to allow compilation without full I/O setup (Fill with your actual load function)
    int actual_num_images = NUM_IMAGES; 
    memset(h_input_data, 128, host_data_size); // Mock data for testing
    memset(h_output_data, 0, host_data_size);  // Initialize output to 0 (for boundary pixels)
    
    if (actual_num_images == 0) {
        fprintf(stderr, "Host: No images loaded. Aborting.\n");
        free(h_input_data); free(h_output_data);
        return 1;
    }

    printf("Host: Ready to process %d images.\n", actual_num_images);


    // --- 1. Device Memory Allocation (GPU) ---
    unsigned char *d_input_data, *d_output_data;
    const size_t device_data_size = (size_t)actual_num_images * PIXELS_PER_IMAGE * sizeof(unsigned char);
    
    cudaError_t err = cudaMalloc((void**)&d_input_data, device_data_size);
    if (err != cudaSuccess) { fprintf(stderr, "CUDA Malloc Input failed: %s\n", cudaGetErrorString(err)); return 1; }
    
    err = cudaMalloc((void**)&d_output_data, device_data_size);
    if (err != cudaSuccess) { fprintf(stderr, "CUDA Malloc Output failed: %s\n", cudaGetErrorString(err)); return 1; }


    // --- 2. Data Transfer H->D (Input Data) ---
    double start_transfer_time = MPI_Wtime();
    err = cudaMemcpy(d_input_data, h_input_data, device_data_size, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { fprintf(stderr, "CUDA Memcpy HtoD failed: %s\n", cudaGetErrorString(err)); return 1; }
    
    // Initialize the output buffer on the device to zero for padding (boundary pixels)
    cudaMemset(d_output_data, 0, device_data_size);

    // Transfer Kernel to constant memory (fast read-only access)
    err = cudaMemcpyToSymbol(d_kernel, h_kernel, KERNEL_SIZE * KERNEL_SIZE * sizeof(float));
    if (err != cudaSuccess) { fprintf(stderr, "CUDA MemcpyToSymbol failed: %s\n", cudaGetErrorString(err)); return 1; }
    
    double end_transfer_time = MPI_Wtime();
    double transfer_time = end_transfer_time - start_transfer_time;
    printf("Host: Data Transfer H->D took %.4f seconds.\n", transfer_time);


    // --- 3. Kernel Launch Configuration and Execution ---

    // Calculate Grid Size (must cover the entire image area for TILE_DIM)
    const int grid_w = (IMAGE_WIDTH + TILE_DIM - 1) / TILE_DIM;
    const int grid_h = (IMAGE_HEIGHT + TILE_DIM - 1) / TILE_DIM;
    
    // Grid: (X=Tiles per row, Y=Tiles per col, Z=Number of images)
    dim3 grid_size(grid_w, grid_h, actual_num_images);
    
    // Block: (X=TILE_DIM, Y=BLOCK_ROWS, Z=1) -> 32 x 8 = 256 threads per block
    dim3 block_size(TILE_DIM, BLOCK_ROWS, 1);
    
    // Shared memory size required: SHARED_SIZE * SHARED_SIZE * sizeof(unsigned char)
    const size_t shared_mem_bytes = SHARED_SIZE * SHARED_SIZE * sizeof(unsigned char);

    printf("Host: Kernel Launching...\n");
    printf("Host: Grid Size (%d, %d, %d), Block Size (%d, %d, 1), Shared Mem: %zu bytes\n", 
           grid_w, grid_h, actual_num_images, TILE_DIM, BLOCK_ROWS, shared_mem_bytes);
    
    // Start timing the pure kernel execution
    double start_kernel_time = MPI_Wtime();
    
    // Launch the Tiled Kernel
    convolution_kernel_tiled<<<grid_size, block_size, shared_mem_bytes>>>(
        d_input_data, d_output_data, actual_num_images
    );
    
    // Synchronize the host with the device
    cudaDeviceSynchronize();
    
    double end_kernel_time = MPI_Wtime();
    double kernel_time = end_kernel_time - start_kernel_time;
    printf("Host: PURE Kernel Execution Time (T_CUDA): %.4f seconds\n", kernel_time);


    // --- 4. Data Transfer D->H (Output Results) ---
    double start_d_to_h = MPI_Wtime();
    err = cudaMemcpy(h_output_data, d_output_data, device_data_size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { fprintf(stderr, "CUDA Memcpy DtoH failed: %s\n", cudaGetErrorString(err)); return 1; }
    double end_d_to_h = MPI_Wtime();
    printf("Host: Data Transfer D->H took %.4f seconds.\n", end_d_to_h - start_d_to_h);
    
    
    // --- 5. Cleanup ---

    cudaFree(d_input_data);
    cudaFree(d_output_data);
    free(h_input_data);
    free(h_output_data);

    // Final total parallel time reported to be:
    printf("\n--- TOTAL CUDA PARALLEL TIME (T_total = T_H->D + T_Kernel + T_D->H) ---\n");
    printf("T_Total: %.4f seconds\n", transfer_time + kernel_time + (end_d_to_h - start_d_to_h));
    
    return 0;
}