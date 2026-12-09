#include <stdio.h>
#include <hip/hip_runtime.h>

__global__ void whoami(void) {
    int block_id =
        blockIdx.x +
        blockIdx.y * gridDim.x +
        blockIdx.z * gridDim.x * gridDim.y;

    int block_offset = block_id * blockDim.x * blockDim.y * blockDim.z;

    int thread_offset =
        threadIdx.x +
        threadIdx.y * blockDim.x + 
        threadIdx.z * blockDim.x * blockDim.y;

    int id = block_offset + thread_offset;

    printf("%04d | Block(%d %d %d) = %3d | Thread(%d %d %d) = %3d\n",
            id,
            blockIdx.x, blockIdx.y, blockIdx.z, block_id,
            threadIdx.x, threadIdx.y, threadIdx.z, thread_offset);
}

int main(int argc, char *argv[]) {
    const int b_x = 8, b_y = 8, b_z = 8;
    const int t_x = 8, t_y = 8, t_z = 8;

    int block_per_grid = b_x * b_y * b_z;
    int threads_per_block = t_x * t_y * t_z;

    printf("%d block/grid\n", block_per_grid);
    printf("%d thread/block\n", threads_per_block);
    printf("Total Threads = %d\n", block_per_grid * threads_per_block);

    dim3 blockPerGrid(b_x, b_y, b_z);
    dim3 threadPerBlock(t_x, t_y, t_z);
    int t = 10;

    whoami<<<blockPerGrid, threadPerBlock>>>();
    if(!hipDeviceSynchronize()) return 1;
    return 0;
}

