#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double get_time() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void matmul_cpu(int* A, int* B, int* C, int m, int k, int n) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int sum = 0;
            for (int l = 0; l < k; ++l) {
                sum += A[i * k + l] * B[l * n + j];
            }
            C[i * n + j] = sum;
        }
    }

}

__global__ void matmul(int* A, int* B, int* C, int m, int k, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;

    if(i < m && j < n) {
        int sum = 0;
        for (int l = 0; l < k; ++l) {
            sum += A[i * k + l] * B[l * n + j];
        }
        C[i * n + j] = sum;
    }
}

void init_matrix(int* mat, int x, int y) {
    for (int i = 0; i < x; ++i) {
        for (int j = 0; j < y; ++j) {
            int idx = i + j * x;
            mat[idx] = i + j;
         }
    }
}

void print_matrix(int* mat, int x, int y) {
    printf("[");
    for (int i = 0; i < x; ++i) {
        printf("[");
        for (int j = 0; j < y; ++j) {
            int idx = i + j * x;
            printf("%d, ", mat[idx]);
         }
        printf("\b\b],\n");
    }
    printf("]\n");
}

int main(int argc, char* argv[]) {
    // Define Matrix
    int M       = 1024;
    int K       = 1024;
    int N       = 1024;
    size_t size_mk = M * K * sizeof(int);
    size_t size_kn = K * N * sizeof(int);
    size_t size_mn = M * N * sizeof(int);

    int* host_a = (int*)malloc(size_mk);
    int* host_b = (int*)malloc(size_kn);
    int* host_c = (int*)malloc(size_mn);

    init_matrix(host_a, M, K);
    init_matrix(host_b, K, N);

    // Device Allocation
    int *device_a, *device_b, *device_c;
    (void)hipMalloc(&device_a, size_mk);
    (void)hipMalloc(&device_b, size_kn);
    (void)hipMalloc(&device_c, size_mn);

    (void)hipMemcpy(device_a, host_a, size_mk, hipMemcpyHostToDevice);
    (void)hipMemcpy(device_b, host_b, size_kn, hipMemcpyHostToDevice);

    // Kernel Configuration
    dim3 BLOCK_SIZE(256, 256);
    dim3 GRID((N + BLOCK_SIZE.x - 1) / BLOCK_SIZE.x,
              (M + BLOCK_SIZE.y - 1) / BLOCK_SIZE.y);

    // Launch kernel
    double start = get_time();
    matmul<<<GRID, BLOCK_SIZE>>>(device_a, device_b, device_c, M, K, N);
    (void)hipDeviceSynchronize();
    double end = get_time();

    (void)hipMemcpy(host_c, device_c, size_mn, hipMemcpyDeviceToHost);
    printf("end - start = %F\n", end - start);
    // print_matrix(host_a, M, K);
    // print_matrix(host_b, K, N);
    // print_matrix(host_c, M, N);

    return 0;
}
