// DCNv2 PyTorch CUDA 扩展 C++ 绑定
// 兼容 CUDA 10.2+

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>

// 前向声明 CUDA 函数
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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);


// PyTorch 前向传播接口
torch::Tensor dcn_v2_cuda_forward(
    torch::Tensor input,
    torch::Tensor offset,
    torch::Tensor mask,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int deformable_group)
{
    // 检查输入
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(offset.is_cuda(), "offset must be a CUDA tensor");
    TORCH_CHECK(mask.is_cuda(), "mask must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be a CUDA tensor");

    const int batch_size = input.size(0);
    const int channels = input.size(1);
    const int height = input.size(2);
    const int width = input.size(3);

    const int channels_out = weight.size(0);
    const int channels_kernel = weight.size(1);

    const int height_out = (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    const int width_out = (width + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;

    // 创建列缓冲区
    auto columns = torch::zeros({channels * kernel_h * kernel_w, batch_size * height_out * width_out},
                                input.options());

    // 创建输出张量
    auto output = torch::zeros({batch_size, channels_out, height_out, width_out}, input.options());

    // 获取 CUDA 流
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // 调用 CUDA 核函数
    modulated_deformable_im2col_cuda(
        input.data_ptr<float>(),
        offset.data_ptr<float>(),
        mask.data_ptr<float>(),
        batch_size, channels, height, width,
        height_out, width_out,
        kernel_h, kernel_w,
        pad_h, pad_w,
        stride_h, stride_w,
        dilation_h, dilation_w,
        deformable_group,
        columns.data_ptr<float>(),
        stream);

    // 矩阵乘法计算输出
    // weight: (channels_out, channels_kernel * kernel_h * kernel_w)
    // columns: (channels * kernel_h * kernel_w, batch_size * height_out * width_out)
    auto weight_flat = weight.view({channels_out, channels_kernel * kernel_h * kernel_w});
    auto output_flat = output.view({batch_size, channels_out, height_out * width_out});

    for (int b = 0; b < batch_size; ++b)
    {
        auto columns_b = columns.narrow(1, b * height_out * width_out, height_out * width_out);
        output_flat[b] = torch::mm(weight_flat, columns_b);
    }

    // 添加偏置
    output = output + bias.view({1, channels_out, 1, 1});

    return output;
}


// PyTorch 反向传播接口
std::vector<torch::Tensor> dcn_v2_cuda_backward(
    torch::Tensor input,
    torch::Tensor offset,
    torch::Tensor mask,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor grad_output,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int deformable_group)
{
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");

    const int batch_size = input.size(0);
    const int channels = input.size(1);
    const int height = input.size(2);
    const int width = input.size(3);

    const int channels_out = weight.size(0);
    const int channels_kernel = weight.size(1);

    const int height_out = (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    const int width_out = (width + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;

    // 创建梯度张量
    auto grad_input = torch::zeros_like(input);
    auto grad_offset = torch::zeros_like(offset);
    auto grad_mask = torch::zeros_like(mask);
    auto grad_weight = torch::zeros_like(weight);
    auto grad_bias = grad_output.sum({0, 2, 3});

    // 创建列缓冲区
    auto columns = torch::zeros({channels * kernel_h * kernel_w, batch_size * height_out * width_out},
                                input.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // 计算梯度
    auto weight_flat = weight.view({channels_out, channels_kernel * kernel_h * kernel_w});
    auto grad_output_flat = grad_output.view({batch_size, channels_out, height_out * width_out});

    // 对权重和输入的梯度
    for (int b = 0; b < batch_size; ++b)
    {
        // grad_columns = weight^T * grad_output
        auto grad_output_b = grad_output_flat[b];  // (channels_out, height_out * width_out)
        auto grad_columns = torch::mm(weight_flat.t(), grad_output_b);  // (channels * k * k, h_out * w_out)

        // 对 offset 和 mask 的梯度
        modulated_deformable_im2col_cuda(
            input.data_ptr<float>(),
            offset.data_ptr<float>(),
            mask.data_ptr<float>(),
            batch_size, channels, height, width,
            height_out, width_out,
            kernel_h, kernel_w,
            pad_h, pad_w,
            stride_h, stride_w,
            dilation_h, dilation_w,
            deformable_group,
            columns.data_ptr<float>(),
            stream);

        // 对权重的梯度
        auto columns_b = columns.narrow(1, b * height_out * width_out, height_out * width_out);
        grad_weight += torch::mm(grad_output_b, columns_b.t()).view_as(weight);

        // 对输入的梯度
        modulated_deformable_col2im_cuda(
            grad_columns.data_ptr<float>(),
            offset.data_ptr<float>(),
            mask.data_ptr<float>(),
            1, channels, height, width,
            height_out, width_out,
            kernel_h, kernel_w,
            pad_h, pad_w,
            stride_h, stride_w,
            dilation_h, dilation_w,
            deformable_group,
            grad_input[b].data_ptr<float>(),
            stream);

        // 对 offset 和 mask 的梯度
        modulated_deformable_col2im_coord_cuda(
            grad_columns.data_ptr<float>(),
            input[b].data_ptr<float>(),
            offset[b].data_ptr<float>(),
            mask[b].data_ptr<float>(),
            1, channels, height, width,
            height_out, width_out,
            kernel_h, kernel_w,
            pad_h, pad_w,
            stride_h, stride_w,
            dilation_h, dilation_w,
            deformable_group,
            grad_offset[b].data_ptr<float>(),
            grad_mask[b].data_ptr<float>(),
            stream);
    }

    return {grad_input, grad_offset, grad_mask, grad_weight, grad_bias};
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("dcn_v2_forward", &dcn_v2_cuda_forward, "DCNv2 forward (CUDA)");
    m.def("dcn_v2_backward", &dcn_v2_cuda_backward, "DCNv2 backward (CUDA)");
}
