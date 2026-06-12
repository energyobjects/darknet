#include "darknet_internal.hpp"


__global__ void forward_avgpool_layer_kernel(int n, int w, int h, int c, const float * __restrict__ input, float * __restrict__ output)
{
	// one block per output element; threads cooperate over the spatial extent
	__shared__ float local[BLOCK / WARP_SIZE];

	const int filter = blockIdx.x;
	if (filter >= n) return;

	const int id = threadIdx.x;
	const int k  = filter % c;
	const int b  = filter / c;
	const int spatial = w * h;

	float sum = 0;
	for (int i = id; i < spatial; i += BLOCK)
		sum += input[i + spatial * (k + b*c)];

	sum = warpAllReduceSum(sum);
	if ((id % WARP_SIZE) == 0)
		local[id / WARP_SIZE] = sum;
	__syncthreads();

	if (id == 0) {
		float total = 0;
		for (int i = 0; i < BLOCK / WARP_SIZE; ++i) total += local[i];
		output[filter] = total / spatial;
	}
}

__global__ void backward_avgpool_layer_kernel(int n, int w, int h, int c, float * __restrict__ in_delta, const float * __restrict__ out_delta)
{
	int id = (blockIdx.x + blockIdx.y*gridDim.x) * blockDim.x + threadIdx.x;
	if(id >= n) return;

	int k = id % c;
	id /= c;
	int b = id;

	int i;
	int out_index = (k + c*b);
	for(i = 0; i < w*h; ++i){
		int in_index = i + h*w*(k + b*c);
		in_delta[in_index] += out_delta[out_index] / (w*h);
	}
}

void forward_avgpool_layer_gpu(Darknet::Layer & l, Darknet::NetworkState state)
{
	TAT(TATPARMS);

	size_t n = l.c * l.batch;

	forward_avgpool_layer_kernel<<<n, BLOCK, 0, get_cuda_stream() >>>(n, l.w, l.h, l.c, state.input, l.output_gpu);
	CHECK_CUDA(cudaPeekAtLastError());
}

void backward_avgpool_layer_gpu(Darknet::Layer & l, Darknet::NetworkState state)
{
	TAT(TATPARMS);

	size_t n = l.c * l.batch;

	backward_avgpool_layer_kernel<<<cuda_gridsize(n), BLOCK, 0, get_cuda_stream() >>>(n, l.w, l.h, l.c, state.delta, l.delta_gpu);
	CHECK_CUDA(cudaPeekAtLastError());
}
