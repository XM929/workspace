// DCNv2 CUDA 前向和反向传播核函数
// 兼容 CUDA 10.2+

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>

#define CUDA_KERNEL_LOOP(i, n) \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; \
       i < (n); \
       i += blockDim.x * gridDim.x)

const int CUDA_NUM_THREADS = 256;

inline int GET_BLOCKS(const int N)
{
    return (N + CUDA_NUM_THREADS - 1) / CUDA_NUM_THREADS;
}

template <typename scalar_t>
__device__ scalar_t dmcn_im2col_bilinear(
    const scalar_t *input,
    const int height,
    const int width,
    scalar_t h,
    scalar_t w)
{
    if (h <= -1 || height <= h || w <= -1 || width <= w)
    {
        return 0;
    }

    int h_low = floor(h);
    int w_low = floor(w);
    int h_high = h_low + 1;
    int w_high = w_low + 1;

    scalar_t lh = h - h_low;
    scalar_t lw = w - w_low;
    scalar_t hh = 1 - lh;
    scalar_t hw = 1 - lw;

    scalar_t v1 = 0;
    if (h_low >= 0 && w_low >= 0)
        v1 = input[h_low * width + w_low];
    scalar_t v2 = 0;
    if (h_low >= 0 && w_high <= width - 1)
        v2 = input[h_low * width + w_high];
    scalar_t v3 = 0;
    if (h_high <= height - 1 && w_low >= 0)
        v3 = input[h_high * width + w_low];
    scalar_t v4 = 0;
    if (h_high <= height - 1 && w_high <= width - 1)
        v4 = input[h_high * width + w_high];

    scalar_t w1 = hh * hw, w2 = hh * lw, w3 = lh * hw, w4 = lh * lw;

    return w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
}

template <typename scalar_t>
__device__ scalar_t dmcn_get_gradient_weight(
    scalar_t argmax_h,
    scalar_t argmax_w,
    const int h,
    const int w,
    const int height,
    const int width)
{
    if (argmax_h <= -1 || argmax_h >= height || argmax_w <= -1 || argmax_w >= width)
    {
        return 0;
    }

    int argmax_h_low = floor(argmax_h);
    int argmax_w_low = floor(argmax_w);
    int argmax_h_high = argmax_h_low + 1;
    int argmax_w_high = argmax_w_low + 1;

    scalar_t weight = 0;
    if (h == argmax_h_low && w == argmax_w_low)
        weight = (argmax_h_high - argmax_h) * (argmax_w_high - argmax_w);
    if (h == argmax_h_low && w == argmax_w_high)
        weight = (argmax_h_high - argmax_h) * (argmax_w - argmax_w_low);
    if (h == argmax_h_high && w == argmax_w_low)
        weight = (argmax_h - argmax_h_low) * (argmax_w_high - argmax_w);
    if (h == argmax_h_high && w == argmax_w_high)
        weight = (argmax_h - argmax_h_low) * (argmax_w - argmax_w_low);

    return weight;
}

template <typename scalar_t>
__device__ scalar_t dmcn_get_coordinate_weight(
    scalar_t argmax_h,
    scalar_t argmax_w,
    const int height,
    const int width,
    const scalar_t *im_data,
    const int bp_dir)
{
    if (argmax_h <= -1 || argmax_h >= height || argmax_w <= -1 || argmax_w >= width)
    {
        return 0;
    }

    int argmax_h_low = floor(argmax_h);
    int argmax_w_low = floor(argmax_w);
    int argmax_h_high = argmax_h_low + 1;
    int argmax_w_high = argmax_w_low + 1;

    scalar_t weight = 0;

    if (bp_dir == 0) // 对 h 求导
    {
        if (argmax_h_low >= 0 && argmax_w_low >= 0)
            weight -= (argmax_w_high - argmax_w) * im_data[argmax_h_low * width + argmax_w_low];
        if (argmax_h_low >= 0 && argmax_w_high <= width - 1)
            weight -= (argmax_w - argmax_w_low) * im_data[argmax_h_low * width + argmax_w_high];
        if (argmax_h_high <= height - 1 && argmax_w_low >= 0)
            weight += (argmax_w_high - argmax_w) * im_data[argmax_h_high * width + argmax_w_low];
        if (argmax_h_high <= height - 1 && argmax_w_high <= width - 1)
            weight += (argmax_w - argmax_w_low) * im_data[argmax_h_high * width + argmax_w_high];
    }
    else if (bp_dir == 1) // 对 w 求导
    {
        if (argmax_h_low >= 0 && argmax_w_low >= 0)
            weight -= (argmax_h_high - argmax_h) * im_data[argmax_h_low * width + argmax_w_low];
        if (argmax_h_low >= 0 && argmax_w_high <= width - 1)
            weight += (argmax_h_high - argmax_h) * im_data[argmax_h_low * width + argmax_w_high];
        if (argmax_h_high <= height - 1 && argmax_w_low >= 0)
            weight -= (argmax_h - argmax_h_low) * im_data[argmax_h_high * width + argmax_w_low];
        if (argmax_h_high <= height - 1 && argmax_w_high <= width - 1)
            weight += (argmax_h - argmax_h_low) * im_data[argmax_h_high * width + argmax_w_high];
    }

    return weight;
}

// 前向传播核函数
template <typename scalar_t>
__global__ void modulated_deformable_im2col_cuda_kernel(
    const int n,
    const scalar_t *data_im,
    const scalar_t *data_offset,
    const scalar_t *data_mask,
    const int batch_size,
    const int channels,
    const int height_im,
    const int width_im,
    const int height_col,
    const int width_col,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w,
    const int deformable_group,
    scalar_t *data_col)
{
    CUDA_KERNEL_LOOP(index, n)
    {
        // 计算输出位置
        const int w_col = index % width_col;
        const int h_col = (index / width_col) % height_col;
        const int b_col = (index / width_col / height_col) % batch_size;
        const int c_im = (index / width_col / height_col) / batch_size;
        const int c_col = c_im * kernel_h * kernel_w;

        // 计算 deformable group
        const int deformable_group_index = c_im / (channels / deformable_group);

        // 输入位置
        const int h_in = h_col * stride_h - pad_h;
        const int w_in = w_col * stride_w - pad_w;

        scalar_t *data_col_ptr = data_col + ((c_col * batch_size + b_col) * height_col + h_col) * width_col + w_col;
        const scalar_t *data_im_ptr = data_im + (b_col * channels + c_im) * height_im * width_im;
        const scalar_t *data_offset_ptr = data_offset + (b_col * deformable_group + deformable_group_index) * 2 * kernel_h * kernel_w * height_col * width_col;
        const scalar_t *data_mask_ptr = data_mask + (b_col * deformable_group + deformable_group_index) * kernel_h * kernel_w * height_col * width_col;

        for (int i = 0; i < kernel_h; ++i)
        {
            for (int j = 0; j < kernel_w; ++j)
            {
                const int data_offset_h_ptr = ((2 * (i * kernel_w + j)) * height_col + h_col) * width_col + w_col;
                const int data_offset_w_ptr = ((2 * (i * kernel_w + j) + 1) * height_col + h_col) * width_col + w_col;
                const int data_mask_ptr_idx = ((i * kernel_w + j) * height_col + h_col) * width_col + w_col;

                const scalar_t offset_h = data_offset_ptr[data_offset_h_ptr];
                const scalar_t offset_w = data_offset_ptr[data_offset_w_ptr];
                const scalar_t mask = data_mask_ptr[data_mask_ptr_idx];

                scalar_t val = 0;
                const scalar_t h_im_sample = h_in + i * dilation_h + offset_h;
                const scalar_t w_im_sample = w_in + j * dilation_w + offset_w;

                val = dmcn_im2col_bilinear(data_im_ptr, height_im, width_im, h_im_sample, w_im_sample);
                *data_col_ptr = val * mask;

                data_col_ptr += batch_size * height_col * width_col;
            }
        }
    }
}

// 反向传播核函数 - 对输入的梯度
template <typename scalar_t>
__global__ void modulated_deformable_col2im_cuda_kernel(
    const int n,
    const scalar_t *data_col,
    const scalar_t *data_offset,
    const scalar_t *data_mask,
    const int batch_size,
    const int channels,
    const int height_im,
    const int width_im,
    const int height_col,
    const int width_col,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w,
    const int deformable_group,
    scalar_t *grad_im)
{
    CUDA_KERNEL_LOOP(index, n)
    {
        const int j = (index / width_col / height_col / batch_size) % kernel_w;
        const int i = (index / width_col / height_col / batch_size / kernel_w) % kernel_h;
        const int c = index / width_col / height_col / batch_size / kernel_w / kernel_h;

        const int deformable_group_index = c / (channels / deformable_group);

        int w_out = index % width_col;
        int h_out = (index / width_col) % height_col;
        int b = (index / width_col / height_col) % batch_size;
        int w_in = w_out * stride_w - pad_w;
        int h_in = h_out * stride_h - pad_h;

        const scalar_t *data_offset_ptr = data_offset + (b * deformable_group + deformable_group_index) * 2 * kernel_h * kernel_w * height_col * width_col;
        const scalar_t *data_mask_ptr = data_mask + (b * deformable_group + deformable_group_index) * kernel_h * kernel_w * height_col * width_col;

        const int data_offset_h_ptr = ((2 * (i * kernel_w + j)) * height_col + h_out) * width_col + w_out;
        const int data_offset_w_ptr = ((2 * (i * kernel_w + j) + 1) * height_col + h_out) * width_col + w_out;
        const int data_mask_ptr_idx = ((i * kernel_w + j) * height_col + h_out) * width_col + w_out;

        const scalar_t offset_h = data_offset_ptr[data_offset_h_ptr];
        const scalar_t offset_w = data_offset_ptr[data_offset_w_ptr];
        const scalar_t mask = data_mask_ptr[data_mask_ptr_idx];
        const scalar_t cur_top_grad = data_col[index] * mask;

        const scalar_t cur_inv_h_data = h_in + i * dilation_h + offset_h;
        const scalar_t cur_inv_w_data = w_in + j * dilation_w + offset_w;

        int cur_h = (int)cur_inv_h_data;
        int cur_w = (int)cur_inv_w_data;

        for (int dy = 0; dy <= 1; dy++)
        {
            for (int dx = 0; dx <= 1; dx++)
            {
                if (cur_h + dy >= 0 && cur_h + dy < height_im &&
                    cur_w + dx >= 0 && cur_w + dx < width_im)
                {
                    int cur_bottom_grad_pos = ((b * channels + c) * height_im + cur_h + dy) * width_im + cur_w + dx;
                    scalar_t weight = dmcn_get_gradient_weight(cur_inv_h_data, cur_inv_w_data, cur_h + dy, cur_w + dx, height_im, width_im);
                    atomicAdd(grad_im + cur_bottom_grad_pos, weight * cur_top_grad);
                }
            }
        }
    }
}

// 反向传播核函数 - 对 offset 和 mask 的梯度
template <typename scalar_t>
__global__ void modulated_deformable_col2im_coord_cuda_kernel(
    const int n,
    const scalar_t *data_col,
    const scalar_t *data_im,
    const scalar_t *data_offset,
    const scalar_t *data_mask,
    const int batch_size,
    const int channels,
    const int height_im,
    const int width_im,
    const int height_col,
    const int width_col,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w,
    const int deformable_group,
    scalar_t *grad_offset,
    scalar_t *grad_mask)
{
    CUDA_KERNEL_LOOP(index, n)
    {
        scalar_t val = 0;
        scalar_t mval = 0;
        int w = index % width_col;
        int h = (index / width_col) % height_col;
        int b = (index / width_col / height_col) % batch_size;
        int c = index / width_col / height_col / batch_size;
        int deformable_group_index = c / (kernel_h * kernel_w);
        int col_step = kernel_h * kernel_w;

        int c_per_offset_grp = (channels / deformable_group);

        const int offset_c = c - deformable_group_index * 2 * kernel_h * kernel_w;
        const bool is_h_dir = (offset_c % 2 == 0);
        const int c_bound = is_h_dir ? offset_c / 2 : (offset_c - 1) / 2;
        const int i = c_bound / kernel_w;
        const int j = c_bound % kernel_w;

        int w_in = w * stride_w - pad_w;
        int h_in = h * stride_h - pad_h;

        const scalar_t *data_offset_ptr = data_offset + (b * deformable_group + deformable_group_index) * 2 * kernel_h * kernel_w * height_col * width_col;
        const scalar_t *data_mask_ptr = data_mask + (b * deformable_group + deformable_group_index) * kernel_h * kernel_w * height_col * width_col;

        const int data_offset_h_ptr = ((2 * (i * kernel_w + j)) * height_col + h) * width_col + w;
        const int data_offset_w_ptr = ((2 * (i * kernel_w + j) + 1) * height_col + h) * width_col + w;
        const int data_mask_ptr_idx = ((i * kernel_w + j) * height_col + h) * width_col + w;

        const scalar_t offset_h = data_offset_ptr[data_offset_h_ptr];
        const scalar_t offset_w = data_offset_ptr[data_offset_w_ptr];
        const scalar_t mask_val = data_mask_ptr[data_mask_ptr_idx];

        scalar_t inv_h = h_in + i * dilation_h + offset_h;
        scalar_t inv_w = w_in + j * dilation_w + offset_w;

        if (inv_h <= -1 || inv_w <= -1 || inv_h >= height_im || inv_w >= width_im)
        {
            inv_h = inv_w = -2;
        }

        for (int cur_c = 0; cur_c < c_per_offset_grp; cur_c++)
        {
            const int col_pos = (((cur_c * kernel_h + i) * kernel_w + j) * batch_size + b) * height_col * width_col + h * width_col + w;
            const scalar_t *data_im_ptr = data_im + (b * channels + deformable_group_index * c_per_offset_grp + cur_c) * height_im * width_im;
            const scalar_t col_val = data_col[col_pos];

            if (is_h_dir)
            {
                val += col_val * dmcn_get_coordinate_weight(inv_h, inv_w, height_im, width_im, data_im_ptr, 0) * mask_val;
            }
            else
            {
                val += col_val * dmcn_get_coordinate_weight(inv_h, inv_w, height_im, width_im, data_im_ptr, 1) * mask_val;
            }
            mval += col_val * dmcn_im2col_bilinear(data_im_ptr, height_im, width_im, inv_h, inv_w);
        }

        grad_offset[index] = val;

        if (!is_h_dir && grad_mask != nullptr)
        {
            int mask_idx = (b * deformable_group + deformable_group_index) * kernel_h * kernel_w * height_col * width_col +
                           (i * kernel_w + j) * height_col * width_col + h * width_col + w;
            grad_mask[mask_idx] = mval;
        }
    }
}

// C++ 包装函数
void modulated_deformable_im2col_cuda(
    const float *data_im,
    const float *data_offset,
    const float *data_mask,
    const int batch_size,
    const int channels,
    const int height_im,
    const int width_im,
    const int height_col,
    const int width_col,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w,
    const int deformable_group,
    float *data_col,
    cudaStream_t stream)
{
    const int num_kernels = channels * batch_size * height_col * width_col;

    modulated_deformable_im2col_cuda_kernel<<<GET_BLOCKS(num_kernels), CUDA_NUM_THREADS, 0, stream>>>(
        num_kernels, data_im, data_offset, data_mask,
        batch_size, channels, height_im, width_im, height_col, width_col,
        kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, deformable_group, data_col);
}

void modulated_deformable_col2im_cuda(
    const float *data_col,
    const float *data_offset,
    const float *data_mask,
    const int batch_size,
    const int channels,
    const int height_im,
    const int width_im,
    const int height_col,
    const int width_col,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w,
    const int deformable_group,
    float *grad_im,
    cudaStream_t stream)
{
    const int num_kernels = channels * kernel_h * kernel_w * batch_size * height_col * width_col;

    modulated_deformable_col2im_cuda_kernel<<<GET_BLOCKS(num_kernels), CUDA_NUM_THREADS, 0, stream>>>(
        num_kernels, data_col, data_offset, data_mask,
        batch_size, channels, height_im, width_im, height_col, width_col,
        kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, deformable_group, grad_im);
}

void modulated_deformable_col2im_coord_cuda(
    const float *data_col,
    const float *data_im,
    const float *data_offset,
    const float *data_mask,
    const int batch_size,
    const int channels,
    const int height_im,
    const int width_im,
    const int height_col,
    const int width_col,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w,
    const int deformable_group,
    float *grad_offset,
    float *grad_mask,
    cudaStream_t stream)
{
    const int num_kernels = batch_size * height_col * width_col * 2 * kernel_h * kernel_w * deformable_group;

    modulated_deformable_col2im_coord_cuda_kernel<<<GET_BLOCKS(num_kernels), CUDA_NUM_THREADS, 0, stream>>>(
        num_kernels, data_col, data_im, data_offset, data_mask,
        batch_size, channels, height_im, width_im, height_col, width_col,
        kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, deformable_group, grad_offset, grad_mask);
}
