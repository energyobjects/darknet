// Micro-benchmark for the CUDA kernels changed on the fable-optimizations
// branch.  Links against build/libdarknet.so and calls the exported host
// wrappers, so the same binary can be pointed at a baseline build and an
// optimized build of the library.
//
// Build (once):
//   nvcc -O2 -o bench_cuda benchmark_cuda_kernels.cu -Lbuild/src-lib -ldarknet \
//        -Xlinker -rpath -Xlinker "$PWD/build/src-lib"
//
// Run A/B (or use run_kernel_benchmark.sh):
//   git checkout d17e3525            && cmake --build build -j && ./bench_cuda
//   git checkout fable-optimizations && cmake --build build -j && ./bench_cuda
//
// Each benchmark prints microseconds per call and a checksum of the output
// buffer; checksums should match between runs except where a fix
// intentionally changed numerics (fp64->fp32 conversions are bit-different
// but should agree to ~6 significant digits).

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

// ---- prototypes of the exported darknet wrappers (must match the library) --
float *cuda_make_array(float *x, size_t n);
void cuda_free(float *x_gpu);

void fast_mean_gpu(float *x, int batch, int filters, int spatial, float *mean);
void fast_variance_gpu(float *x, float *mean, int batch, int filters, int spatial, float *variance);
void fast_mean_delta_gpu(float *delta, float *variance, int batch, int filters, int spatial, float *mean_delta);
void fast_variance_delta_gpu(float *x, float *delta, float *mean, float *variance, int batch, int filters, int spatial, float *variance_delta);
void backward_scale_gpu(float *x_norm, float *delta, int batch, int n, int size, float *scale_updates);
void backward_bias_gpu(float *bias_updates, float *delta, int batch, int n, int size);
void adam_update_gpu(float *w, float *d, float *m, float *v, float B1, float B2, float eps, float decay, float rate, int n, int batch, int t);
void upsample_gpu(float *in, int w, int h, int c, int batch, int stride, int forward, float scale, float *out);
void backward_scale_channels_gpu(float *in_w_h_c_delta, int size, int channel_size, int batch_size, int scale_wh, float *in_scales_c, float *out_from_delta, float *in_from_output, float *out_state_delta);
void gradient_array_mish_ongpu(int n, float *activation_input_gpu, float *delta);
void activate_array_mish_ongpu(float *x, int n, float *activation_input_gpu, float *output_gpu);

// ---- helpers ---------------------------------------------------------------

#define CHECK(call)                                                          \
	do {                                                                     \
		cudaError_t err = (call);                                            \
		if (err != cudaSuccess) {                                            \
			fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
				cudaGetErrorString(err), __FILE__, __LINE__);                \
			exit(1);                                                         \
		}                                                                    \
	} while (0)

// deterministic pseudo-random fill so checksums are comparable across runs
static void fill_pattern(std::vector<float> & v, float lo, float hi)
{
	unsigned s = 12345;
	for (auto & f : v) {
		s = s * 1103515245u + 12345u;
		f = lo + (hi - lo) * ((s >> 16) & 0x7fff) / 32768.0f;
	}
}

static float *make_dev(size_t n, float lo, float hi)
{
	std::vector<float> host(n);
	fill_pattern(host, lo, hi);
	return cuda_make_array(host.data(), n);
}

static double checksum(const float *dev, size_t n)
{
	std::vector<float> host(n);
	CHECK(cudaMemcpy(host.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
	double s = 0;
	for (float f : host) s += f;
	return s;
}

static void bench(const char *name, int iters, const std::function<void()> & fn,
	const float *result, size_t result_n)
{
	for (int i = 0; i < 3; ++i) fn();   // warmup
	CHECK(cudaDeviceSynchronize());

	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < iters; ++i) fn();
	CHECK(cudaDeviceSynchronize());
	const auto t1 = std::chrono::steady_clock::now();

	const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
	printf("%-36s %10.2f us/call   checksum % .6e\n", name, us, checksum(result, result_n));
}

// ---- main ------------------------------------------------------------------

int main()
{
	cudaDeviceProp prop;
	CHECK(cudaGetDeviceProperties(&prop, 0));
	printf("device: %s\n\n", prop.name);

	// typical training-time layer shape: batch 4, 256 filters, 76x76
	const int batch = 4, filters = 256, spatial = 76 * 76;
	const size_t N = (size_t)batch * filters * spatial;   // ~5.9M elements
	const int iters = 200;

	float *x      = make_dev(N, -1.0f, 1.0f);
	float *delta  = make_dev(N, -0.1f, 0.1f);
	float *buf_f1 = make_dev(filters, 0.1f, 1.0f);   // per-filter scratch (mean/variance/updates)
	float *buf_f2 = make_dev(filters, 0.1f, 1.0f);
	float *buf_f3 = make_dev(filters, 0.1f, 1.0f);

	bench("fast_mean_gpu", iters,
		[&]{ fast_mean_gpu(x, batch, filters, spatial, buf_f1); }, buf_f1, filters);
	bench("fast_variance_gpu", iters,
		[&]{ fast_variance_gpu(x, buf_f1, batch, filters, spatial, buf_f2); }, buf_f2, filters);
	bench("fast_mean_delta_gpu", iters,
		[&]{ fast_mean_delta_gpu(delta, buf_f2, batch, filters, spatial, buf_f3); }, buf_f3, filters);
	bench("fast_variance_delta_gpu", iters,
		[&]{ fast_variance_delta_gpu(x, delta, buf_f1, buf_f2, batch, filters, spatial, buf_f3); }, buf_f3, filters);
	bench("backward_scale_gpu", iters,
		[&]{ backward_scale_gpu(x, delta, batch, filters, spatial, buf_f3); }, buf_f3, filters);
	bench("backward_bias_gpu", iters,
		[&]{ backward_bias_gpu(buf_f3, delta, batch, filters, spatial); }, buf_f3, filters);

	// Adam: conv-layer-sized weight tensor
	{
		const size_t n = 8 * 1024 * 1024;
		float *w = make_dev(n, -0.5f, 0.5f);
		float *d = make_dev(n, -0.01f, 0.01f);
		float *m = make_dev(n, -0.001f, 0.001f);
		float *v = make_dev(n, 0.0f, 0.0001f);
		bench("adam_update_gpu (8M weights)", iters,
			[&]{ adam_update_gpu(w, d, m, v, 0.9f, 0.999f, 1e-7f, 0.0005f, 0.001f, (int)n, 64, 100); }, w, n);
		cuda_free(w); cuda_free(d); cuda_free(m); cuda_free(v);
	}

	// upsample backward: 38x38x256, stride 2 (typical FPN/YOLO upsample)
	{
		const int uw = 38, uh = 38, uc = 256, ub = 4, stride = 2;
		const size_t n_in = (size_t)uw * uh * uc * ub;
		float *uin  = make_dev(n_in, -1.0f, 1.0f);
		float *uout = make_dev(n_in * stride * stride, -1.0f, 1.0f);
		bench("upsample_gpu backward (38x38x256)", iters,
			[&]{ upsample_gpu(uin, uw, uh, uc, ub, stride, /*forward=*/0, 1.0f, uout); }, uin, n_in);
		cuda_free(uin); cuda_free(uout);
	}

	// scale_channels backward, scale_wh=1 exercises the division->multiply change
	{
		float *osd = make_dev(N, 0.0f, 0.0f);
		float *ofd = make_dev(N, 0.0f, 0.0f);
		bench("backward_scale_channels (wh)", iters,
			[&]{ backward_scale_channels_gpu(delta, (int)N, spatial, (int)(N / batch), 1, x, ofd, x, osd); }, osd, N);
		bench("backward_scale_channels (chan)", iters,
			[&]{ backward_scale_channels_gpu(delta, (int)N, spatial, (int)(N / batch), 0, x, ofd, x, osd); }, osd, N);
		cuda_free(osd); cuda_free(ofd);
	}

	// mish gradient: the tanh -> tanhf fix
	{
		float *act = make_dev(N, -3.0f, 3.0f);
		float *dlt = make_dev(N, -0.1f, 0.1f);
		bench("gradient_array_mish_ongpu", iters,
			[&]{ gradient_array_mish_ongpu((int)N, act, dlt); }, dlt, N);
		cuda_free(act); cuda_free(dlt);
	}

	cuda_free(x); cuda_free(delta);
	cuda_free(buf_f1); cuda_free(buf_f2); cuda_free(buf_f3);
	return 0;
}
