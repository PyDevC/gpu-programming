#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

void vector_add_cpu(int* a, int* b, int* c, int size) {
    for(int i = 0; i < size; ++i) {
        c[i] = a[i] + b[i];
    }
}

__global__ void vector_add_gpu(int* a, int* b, int* c, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size) {
        c[i] = a[i] + b[i];
    }
}

void init_vector(int* vec, int size) {
    for (int i = 0; i < size; ++i) {
        vec[i] = i;
    }
}

void print_vector(int* vec, int size) {
    printf("[");
    for (int i = 0; i < size; ++i) {
        printf("%d, ", vec[i]);
    }
    printf("\b\b]\n");
}

int main(int argc, char* argv[]) {
    // Define the vectors
    int size = 10000;
    size_t vec_size = size * sizeof(int);
    int* host_a = (int*)malloc(vec_size);
    int* host_b = (int*)malloc(vec_size);
    int* host_c = (int*)malloc(vec_size);

    init_vector(host_a, size);
    init_vector(host_b, size);

    int* device_a;
    int* device_b;
    int* device_c;
    (void)hipMalloc(&device_a, vec_size);
    (void)hipMalloc(&device_b, vec_size);
    (void)hipMalloc(&device_c, vec_size);

    (void)hipMemcpy(device_a, host_a, vec_size, hipMemcpyHostToDevice);
    (void)hipMemcpy(device_b, host_b, vec_size, hipMemcpyHostToDevice);

    // Now calculate device constants such as BLOCK_SIZE
    int BLOCK_SIZE = 1024;
    int num_blocks = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // kernel launch
    vector_add_gpu<<<num_blocks, BLOCK_SIZE>>>(device_a, device_b, device_c, size);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(host_c, device_c, vec_size, hipMemcpyDeviceToHost);

    // print_vector(host_c, size);
    return 0;
}
