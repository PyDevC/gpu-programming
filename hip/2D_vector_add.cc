#include <hip/hip_runtime.h>
#include <stdio.h>

__global__ void vector_add_2D(int* a, int* b, int* c, int nx, int ny) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    if (i < nx && j < ny){
        int idx = i + j * nx;
        if(idx < nx * ny) {
            c[idx] = a[idx] + b[idx];
        }
    }
}

void init_vector(int *vec, int x, int y) {
    for (int i = 0; i < x; ++i) {
        for (int j = 0; j < y; ++j) {
            vec[i + j * x] = i + j;
        }
    }
}

void print_vector(int *vec, int x, int y) {
    printf("[");
    for (int i = 0; i < x; ++i) {
        printf("[");
        for (int j = 0; j < x; ++j) {
            printf("%d, ", vec[i * y + j]);
        }
        printf("\b\b],\n");
    }
    printf("]\n");
}

int main(int argc, char* argv[]) {
    int X = 10000;
    int Y = 10000;

    size_t size = X * Y * sizeof(int);

    // Vector Allocation
    int* h_a = (int*)malloc(size);
    int* h_b = (int*)malloc(size);
    int* h_c = (int*)malloc(size);

    int* d_a;
    int* d_b;
    int* d_c;

    (void)hipMalloc(&d_a, size);
    (void)hipMalloc(&d_b, size);
    (void)hipMalloc(&d_c, size);

    init_vector(h_a, X, Y);
    init_vector(h_b, X, Y);

    (void)hipMemcpy(d_a, h_a, size, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_b, h_b, size, hipMemcpyHostToDevice);

    // Kernel Setup
    int BLOCK_SIZE_X = 16;
    int BLOCK_SIZE_Y = 16;

    dim3 BLOCK_SIZE(BLOCK_SIZE_X, BLOCK_SIZE_Y, 1);

    int GRID_SIZE_X = (X + BLOCK_SIZE.x - 1)/ BLOCK_SIZE.x;
    int GRID_SIZE_Y = (Y + BLOCK_SIZE.y - 1)/ BLOCK_SIZE.y;

    dim3 GRID(GRID_SIZE_X, GRID_SIZE_Y, 1);

    vector_add_2D<<<GRID, BLOCK_SIZE>>>(d_a, d_b, d_c, X, Y);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(h_c, d_c, size, hipMemcpyDeviceToHost);

    return 0;
}
