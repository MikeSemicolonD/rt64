//
// RT64
//

#include "rt64_shader_library.h"

#include "common/rt64_common.h"
#include "common/rt64_thread.h"
#include "shared/rt64_render_target_copy.h"
#include "shared/rt64_rsp_vertex_test_z.h"
#include "shared/rt64_rs64_hdr.h"

#include "shaders/FbChangesClearCS.hlsl.spirv.h"
#include "shaders/FbChangesDrawColorPS.hlsl.spirv.h"
#include "shaders/RS64LightsPS.hlsl.spirv.h"
#include "shaders/RS64LightsUpsamplePS.hlsl.spirv.h"
#include "shaders/RS64HdrEncodePS.hlsl.spirv.h"
#include "shaders/RS64DepthResolvePS.hlsl.spirv.h"
#include "shaders/RS64DepthCopyPS.hlsl.spirv.h"
#include "shaders/RS64TerrainVS.hlsl.spirv.h"
#include "shaders/RS64TerrainPS.hlsl.spirv.h"
#include "shaders/RS64VrHandsVS.hlsl.spirv.h"
#include "shaders/RS64VrHandsMeshVS.hlsl.spirv.h"
#include "shaders/RS64VrHandsPS.hlsl.spirv.h"
#ifndef __APPLE__
#   include "shaders/RS64TerrainPSPacks.hlsl.spirv.h"
#   include "shaders/RS64ShadowsPS.hlsl.spirv.h"
#   include "shaders/RS64LightsShadowedPS.hlsl.spirv.h"
#   include "shaders/RS64FogShaftsPS.hlsl.spirv.h"
#   include "shaders/RS64HazeShaftsPS.hlsl.spirv.h"
#   include "shaders/RS64HazeUpsamplePS.hlsl.spirv.h"
#   include "shaders/RS64ShadowsSoftPS.hlsl.spirv.h"
#   include "shaders/RS64ShadowBlurPS.hlsl.spirv.h"
#   include "shaders/RS64ShadowBlurVPS.hlsl.spirv.h"
#   include "shaders/RS64ShadowBlurWaterPS.hlsl.spirv.h"
#   include "shaders/RS64ShadowBlurSunPS.hlsl.spirv.h"
#   include "shaders/RS64ShadowTemporalPS.hlsl.spirv.h"
#   include "shaders/RS64WaterMirrorPS.hlsl.spirv.h"
#   include "shaders/RS64WaterMirrorNegPS.hlsl.spirv.h"
#endif
#include "shaders/FbChangesDrawDepthPS.hlsl.spirv.h"
#include "shaders/FbReadAnyChangesCS.hlsl.spirv.h"
#include "shaders/FbReadAnyFullCS.hlsl.spirv.h"
#include "shaders/FbReinterpretCS.hlsl.spirv.h"
#include "shaders/FbReinterpretCSHDR.hlsl.spirv.h"
#include "shaders/FbWriteColorCS.hlsl.spirv.h"
#include "shaders/FbWriteDepthCS.hlsl.spirv.h"
#include "shaders/FbWriteDepthCSMS.hlsl.spirv.h"
#include "shaders/GaussianFilterRGB3x3CS.hlsl.spirv.h"
#include "shaders/BoxFilterCS.hlsl.spirv.h"
#include "shaders/BoxFilterCSHDR.hlsl.spirv.h"
#include "shaders/BicubicScalingCS.hlsl.spirv.h"
#include "shaders/HistogramAverageCS.hlsl.spirv.h"
#include "shaders/HistogramClearCS.hlsl.spirv.h"
#include "shaders/HistogramSetCS.hlsl.spirv.h"
#include "shaders/IdleCS.hlsl.spirv.h"
#include "shaders/LuminanceHistogramCS.hlsl.spirv.h"
#include "shaders/RSPModifyCS.hlsl.spirv.h"
#include "shaders/RSPProcessCS.hlsl.spirv.h"
#include "shaders/RSPSmoothNormalCS.hlsl.spirv.h"
#include "shaders/RSPVertexTestZCS.hlsl.spirv.h"
#include "shaders/RSPVertexTestZCSMS.hlsl.spirv.h"
#include "shaders/RSPWorldCS.hlsl.spirv.h"
#include "shaders/RtCopyColorToDepthPS.hlsl.spirv.h"
#include "shaders/RtCopyColorToDepth2XPS.hlsl.spirv.h"
#include "shaders/RtCopyColorToDepth4XPS.hlsl.spirv.h"
#include "shaders/RtCopyColorToDepth8XPS.hlsl.spirv.h"
#include "shaders/RtCopyDepthToColorPS.hlsl.spirv.h"
#include "shaders/RtCopyDepthToColor2XPS.hlsl.spirv.h"
#include "shaders/RtCopyDepthToColor4XPS.hlsl.spirv.h"
#include "shaders/RtCopyDepthToColor8XPS.hlsl.spirv.h"
#include "shaders/TextureCopyPS.hlsl.spirv.h"
#include "shaders/TextureDecodeCS.hlsl.spirv.h"
#include "shaders/TextureResolveSamples2XPS.hlsl.spirv.h"
#include "shaders/TextureResolveSamples4XPS.hlsl.spirv.h"
#include "shaders/TextureResolveSamples8XPS.hlsl.spirv.h"
#include "shaders/VideoInterfacePSRegular.hlsl.spirv.h"
#include "shaders/VideoInterfacePSPixel.hlsl.spirv.h"
#include "shaders/FullScreenVS.hlsl.spirv.h"
#include "shaders/FxaaPS.hlsl.spirv.h"
#include "shaders/Im3DVS.hlsl.spirv.h"
#include "shaders/ComposePS.hlsl.spirv.h"
#include "shaders/DebugPS.hlsl.spirv.h"
#include "shaders/Im3DPS.hlsl.spirv.h"
#include "shaders/PostProcessPS.hlsl.spirv.h"

#ifdef _WIN32
#   include "shaders/FbChangesClearCS.hlsl.dxil.h"
#   include "shaders/FbChangesDrawColorPS.hlsl.dxil.h"
#   include "shaders/RS64LightsPS.hlsl.dxil.h"
#   include "shaders/RS64LightsUpsamplePS.hlsl.dxil.h"
#   include "shaders/RS64HdrEncodePS.hlsl.dxil.h"
#   include "shaders/RS64DepthResolvePS.hlsl.dxil.h"
#   include "shaders/RS64DepthCopyPS.hlsl.dxil.h"
#   include "shaders/RS64TerrainVS.hlsl.dxil.h"
#   include "shaders/RS64TerrainPS.hlsl.dxil.h"
#   include "shaders/RS64VrHandsVS.hlsl.dxil.h"
#   include "shaders/RS64VrHandsMeshVS.hlsl.dxil.h"
#   include "shaders/RS64VrHandsPS.hlsl.dxil.h"
#   include "shaders/RS64TerrainPSPacks.hlsl.dxil.h"
#   include "shaders/RS64ShadowsPS.hlsl.dxil.h"
#   include "shaders/RS64LightsShadowedPS.hlsl.dxil.h"
#   include "shaders/RS64FogShaftsPS.hlsl.dxil.h"
#   include "shaders/RS64HazeShaftsPS.hlsl.dxil.h"
#   include "shaders/RS64HazeUpsamplePS.hlsl.dxil.h"
#   include "shaders/RS64ShadowsSoftPS.hlsl.dxil.h"
#   include "shaders/RS64ShadowBlurPS.hlsl.dxil.h"
#   include "shaders/RS64ShadowBlurVPS.hlsl.dxil.h"
#   include "shaders/RS64ShadowBlurWaterPS.hlsl.dxil.h"
#   include "shaders/RS64ShadowBlurSunPS.hlsl.dxil.h"
#   include "shaders/RS64ShadowTemporalPS.hlsl.dxil.h"
#   include "shaders/RS64WaterMirrorPS.hlsl.dxil.h"
#   include "shaders/RS64WaterMirrorNegPS.hlsl.dxil.h"
#   include "shaders/FbChangesDrawDepthPS.hlsl.dxil.h"
#   include "shaders/FbReadAnyChangesCS.hlsl.dxil.h"
#   include "shaders/FbReadAnyFullCS.hlsl.dxil.h"
#   include "shaders/FbReinterpretCS.hlsl.dxil.h"
#   include "shaders/FbReinterpretCSHDR.hlsl.dxil.h"
#   include "shaders/FbWriteColorCS.hlsl.dxil.h"
#   include "shaders/FbWriteDepthCS.hlsl.dxil.h"
#   include "shaders/FbWriteDepthCSMS.hlsl.dxil.h"
#   include "shaders/GaussianFilterRGB3x3CS.hlsl.dxil.h"
#   include "shaders/BoxFilterCS.hlsl.dxil.h"
#   include "shaders/BoxFilterCSHDR.hlsl.dxil.h"
#   include "shaders/BicubicScalingCS.hlsl.dxil.h"
#   include "shaders/HistogramAverageCS.hlsl.dxil.h"
#   include "shaders/HistogramClearCS.hlsl.dxil.h"
#   include "shaders/HistogramSetCS.hlsl.dxil.h"
#   include "shaders/IdleCS.hlsl.dxil.h"
#   include "shaders/LuminanceHistogramCS.hlsl.dxil.h"
#   include "shaders/RSPModifyCS.hlsl.dxil.h"
#   include "shaders/RSPProcessCS.hlsl.dxil.h"
#   include "shaders/RSPSmoothNormalCS.hlsl.dxil.h"
#   include "shaders/RSPVertexTestZCS.hlsl.dxil.h"
#   include "shaders/RSPVertexTestZCSMS.hlsl.dxil.h"
#   include "shaders/RSPWorldCS.hlsl.dxil.h"
#   include "shaders/RtCopyColorToDepthPS.hlsl.dxil.h"
#   include "shaders/RtCopyColorToDepth2XPS.hlsl.dxil.h"
#   include "shaders/RtCopyColorToDepth4XPS.hlsl.dxil.h"
#   include "shaders/RtCopyColorToDepth8XPS.hlsl.dxil.h"
#   include "shaders/RtCopyDepthToColorPS.hlsl.dxil.h"
#   include "shaders/RtCopyDepthToColor2XPS.hlsl.dxil.h"
#   include "shaders/RtCopyDepthToColor4XPS.hlsl.dxil.h"
#   include "shaders/RtCopyDepthToColor8XPS.hlsl.dxil.h"
#   include "shaders/TextureCopyPS.hlsl.dxil.h"
#   include "shaders/TextureDecodeCS.hlsl.dxil.h"
#   include "shaders/TextureResolveSamples2XPS.hlsl.dxil.h"
#   include "shaders/TextureResolveSamples4XPS.hlsl.dxil.h"
#   include "shaders/TextureResolveSamples8XPS.hlsl.dxil.h"
#   include "shaders/VideoInterfacePSRegular.hlsl.dxil.h"
#   include "shaders/VideoInterfacePSPixel.hlsl.dxil.h"
#   include "shaders/FullScreenVS.hlsl.dxil.h"
#   include "shaders/FxaaPS.hlsl.dxil.h"
#   include "shaders/Im3DVS.hlsl.dxil.h"
#   include "shaders/ComposePS.hlsl.dxil.h"
#   include "shaders/DebugPS.hlsl.dxil.h"
#   include "shaders/Im3DPS.hlsl.dxil.h"
#   include "shaders/PostProcessPS.hlsl.dxil.h"
#elif defined(__APPLE__)
#   include "shaders/FbChangesClearCS.hlsl.metal.h"
#   include "shaders/FbChangesDrawColorPS.hlsl.metal.h"
#   include "shaders/RS64LightsPS.hlsl.metal.h"
#   include "shaders/RS64LightsUpsamplePS.hlsl.metal.h"
#   include "shaders/RS64HdrEncodePS.hlsl.metal.h"
#   include "shaders/RS64DepthResolvePS.hlsl.metal.h"
#   include "shaders/RS64DepthCopyPS.hlsl.metal.h"
#   include "shaders/RS64TerrainVS.hlsl.metal.h"
#   include "shaders/RS64TerrainPS.hlsl.metal.h"
#   include "shaders/RS64VrHandsVS.hlsl.metal.h"
#   include "shaders/RS64VrHandsMeshVS.hlsl.metal.h"
#   include "shaders/RS64VrHandsPS.hlsl.metal.h"
#   include "shaders/FbChangesDrawDepthPS.hlsl.metal.h"
#   include "shaders/FbReadAnyChangesCS.hlsl.metal.h"
#   include "shaders/FbReadAnyFullCS.hlsl.metal.h"
#   include "shaders/FbReinterpretCS.hlsl.metal.h"
#   include "shaders/FbReinterpretCSHDR.hlsl.metal.h"
#   include "shaders/FbWriteColorCS.hlsl.metal.h"
#   include "shaders/FbWriteDepthCS.hlsl.metal.h"
#   include "shaders/FbWriteDepthCSMS.hlsl.metal.h"
#   include "shaders/GaussianFilterRGB3x3CS.hlsl.metal.h"
#   include "shaders/BoxFilterCS.hlsl.metal.h"
#   include "shaders/BoxFilterCSHDR.hlsl.metal.h"
#   include "shaders/BicubicScalingCS.hlsl.metal.h"
#   include "shaders/HistogramAverageCS.hlsl.metal.h"
#   include "shaders/HistogramClearCS.hlsl.metal.h"
#   include "shaders/HistogramSetCS.hlsl.metal.h"
#   include "shaders/IdleCS.hlsl.metal.h"
#   include "shaders/LuminanceHistogramCS.hlsl.metal.h"
#   include "shaders/RSPModifyCS.hlsl.metal.h"
#   include "shaders/RSPProcessCS.hlsl.metal.h"
#   include "shaders/RSPSmoothNormalCS.hlsl.metal.h"
#   include "shaders/RSPVertexTestZCS.hlsl.metal.h"
#   include "shaders/RSPVertexTestZCSMS.hlsl.metal.h"
#   include "shaders/RSPWorldCS.hlsl.metal.h"
#   include "shaders/RtCopyColorToDepthPS.hlsl.metal.h"
#   include "shaders/RtCopyColorToDepth2XPS.hlsl.metal.h"
#   include "shaders/RtCopyColorToDepth4XPS.hlsl.metal.h"
#   include "shaders/RtCopyColorToDepth8XPS.hlsl.metal.h"
#   include "shaders/RtCopyDepthToColorPS.hlsl.metal.h"
#   include "shaders/RtCopyDepthToColor2XPS.hlsl.metal.h"
#   include "shaders/RtCopyDepthToColor4XPS.hlsl.metal.h"
#   include "shaders/RtCopyDepthToColor8XPS.hlsl.metal.h"
#   include "shaders/TextureCopyPS.hlsl.metal.h"
#   include "shaders/TextureDecodeCS.hlsl.metal.h"
#   include "shaders/TextureResolveSamples2XPS.hlsl.metal.h"
#   include "shaders/TextureResolveSamples4XPS.hlsl.metal.h"
#   include "shaders/TextureResolveSamples8XPS.hlsl.metal.h"
#   include "shaders/VideoInterfacePSRegular.hlsl.metal.h"
#   include "shaders/VideoInterfacePSPixel.hlsl.metal.h"
#   include "shaders/FullScreenVS.hlsl.metal.h"
#   include "shaders/FxaaPS.hlsl.metal.h"
#   include "shaders/Im3DVS.hlsl.metal.h"
#   include "shaders/ComposePS.hlsl.metal.h"
#   include "shaders/DebugPS.hlsl.metal.h"
#   include "shaders/Im3DPS.hlsl.metal.h"
#   include "shaders/PostProcessPS.hlsl.metal.h"
#endif

#include "shared/rt64_fb_common.h"
#include "shared/rt64_fb_reinterpret.h"
#include "shared/rt64_rs64_terrain_cb.h"
#include "shared/rt64_rs64_vr_hands_cb.h"
#include "shared/rt64_texture_copy.h"
#include "shared/rt64_video_interface.h"

#include "rt64_descriptor_sets.h"
#include "rt64_render_target.h"

#ifdef _WIN32
#   define CREATE_SHADER_INPUTS(DXIL_BLOB, SPIRV_BLOB, MSL_BLOB, ENTRY_NAME, SHADER_FORMAT)\
        (SHADER_FORMAT == RenderShaderFormat::DXIL) ? DXIL_BLOB : (SHADER_FORMAT == RenderShaderFormat::SPIRV) ? SPIRV_BLOB : nullptr,\
        (SHADER_FORMAT == RenderShaderFormat::DXIL) ? sizeof(DXIL_BLOB) : (SHADER_FORMAT == RenderShaderFormat::SPIRV) ? sizeof(SPIRV_BLOB) : 0,\
        ENTRY_NAME,\
        SHADER_FORMAT
#elif defined(__APPLE__)
#   define CREATE_SHADER_INPUTS(DXIL_BLOB, SPIRV_BLOB, MSL_BLOB, ENTRY_NAME, SHADER_FORMAT)\
        (SHADER_FORMAT == RenderShaderFormat::METAL) ? MSL_BLOB : (SHADER_FORMAT == RenderShaderFormat::SPIRV) ? SPIRV_BLOB : nullptr,\
        (SHADER_FORMAT == RenderShaderFormat::METAL) ? sizeof(MSL_BLOB) : (SHADER_FORMAT == RenderShaderFormat::SPIRV) ? sizeof(SPIRV_BLOB) : 0,\
        ENTRY_NAME,\
        SHADER_FORMAT
#else
#   define CREATE_SHADER_INPUTS(DXIL_BLOB, SPIRV_BLOB, MSL_BLOB, ENTRY_NAME, SHADER_FORMAT)\
        (SHADER_FORMAT == RenderShaderFormat::SPIRV) ? SPIRV_BLOB : nullptr,\
        (SHADER_FORMAT == RenderShaderFormat::SPIRV) ? sizeof(SPIRV_BLOB) : 0,\
        ENTRY_NAME,\
        SHADER_FORMAT
#endif

namespace RT64 {
    // ShaderLibrary

    ShaderLibrary::ShaderLibrary(bool usesHDR, bool usesHardwareResolve) {
        this->usesHDR = usesHDR;
        this->usesHardwareResolve = usesHardwareResolve;
        rs64Traced = std::make_unique<RS64TracedBuild>(*this);
    }

    ShaderLibrary::~ShaderLibrary() {
        // Its thread writes the records below.
        rs64Traced.reset();
    }

    void ShaderLibrary::setupCommonShaders(RenderInterface *rhi, RenderDevice *device) {
        assert(rhi != nullptr);
        assert(device != nullptr);

        // Retrieve the shader format used by the RHI.
        const RenderInterfaceCapabilities interfaceCapabilities = rhi->getCapabilities();
        const RenderDeviceCapabilities deviceCapabilities = device->getCapabilities();
        const RenderShaderFormat shaderFormat = interfaceCapabilities.shaderFormat;
        RenderPipelineLayoutBuilder layoutBuilder;

        // Create shaders shared across all pipelines.
        std::unique_ptr<RenderShader> fullScreenVertexShader = device->createShader(CREATE_SHADER_INPUTS(FullScreenVSBlobDXIL, FullScreenVSBlobSPIRV, FullScreenVSBlobMSL, "VSMain", shaderFormat));
        
        auto fillSamplerSet = [&](SamplerSet &set, RenderFilter filter, bool anisotropyEnabled) {
            RenderSamplerDesc samplerDesc;
            samplerDesc.anisotropyEnabled = anisotropyEnabled;
            samplerDesc.minFilter = filter;
            samplerDesc.magFilter = filter;
            samplerDesc.addressW = RenderTextureAddressMode::CLAMP;

            // This matches the bias used in the shader when native samplers are not used.
            samplerDesc.mipLODBias = -0.25f;

            // WRAP.
            samplerDesc.addressU = RenderTextureAddressMode::WRAP;
            samplerDesc.addressV = RenderTextureAddressMode::WRAP;
            set.wrapWrap = device->createSampler(samplerDesc);

            samplerDesc.addressU = RenderTextureAddressMode::WRAP;
            samplerDesc.addressV = RenderTextureAddressMode::MIRROR;
            set.wrapMirror = device->createSampler(samplerDesc);

            samplerDesc.addressU = RenderTextureAddressMode::WRAP;
            samplerDesc.addressV = RenderTextureAddressMode::CLAMP;
            set.wrapClamp = device->createSampler(samplerDesc);

            // MIRROR.
            samplerDesc.addressU = RenderTextureAddressMode::MIRROR;
            samplerDesc.addressV = RenderTextureAddressMode::WRAP;
            set.mirrorWrap = device->createSampler(samplerDesc);

            samplerDesc.addressU = RenderTextureAddressMode::MIRROR;
            samplerDesc.addressV = RenderTextureAddressMode::MIRROR;
            set.mirrorMirror = device->createSampler(samplerDesc);

            samplerDesc.addressU = RenderTextureAddressMode::MIRROR;
            samplerDesc.addressV = RenderTextureAddressMode::CLAMP;
            set.mirrorClamp = device->createSampler(samplerDesc);

            // CLAMP.
            samplerDesc.addressU = RenderTextureAddressMode::CLAMP;
            samplerDesc.addressV = RenderTextureAddressMode::WRAP;
            set.clampWrap = device->createSampler(samplerDesc);

            samplerDesc.addressU = RenderTextureAddressMode::CLAMP;
            samplerDesc.addressV = RenderTextureAddressMode::MIRROR;
            set.clampMirror = device->createSampler(samplerDesc);

            samplerDesc.addressU = RenderTextureAddressMode::CLAMP;
            samplerDesc.addressV = RenderTextureAddressMode::CLAMP;
            set.clampClamp = device->createSampler(samplerDesc);

            // BORDER.
            samplerDesc.addressU = RenderTextureAddressMode::BORDER;
            samplerDesc.addressV = RenderTextureAddressMode::BORDER;
            set.borderBorder = device->createSampler(samplerDesc);
        };

        fillSamplerSet(samplerLibrary.nearest, RenderFilter::NEAREST, false);
        fillSamplerSet(samplerLibrary.linear, RenderFilter::LINEAR, true);

        // Bicubic scaling.
        {
            BicubicScalingDescriptorSet descriptorSet(samplerLibrary);
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 4, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            bicubicScaling.pipelineLayout = layoutBuilder.create(device);
            
            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(BicubicScalingCSBlobDXIL, BicubicScalingCSBlobSPIRV, BicubicScalingCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(bicubicScaling.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            bicubicScaling.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Box filter.
        {
            BoxFilterDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 6, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            boxFilter.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = usesHDR
                ? device->createShader(CREATE_SHADER_INPUTS(BoxFilterCSHDRBlobDXIL, BoxFilterCSHDRBlobSPIRV, BoxFilterCSHDRBlobMSL, "CSMain", shaderFormat))
                : device->createShader(CREATE_SHADER_INPUTS(BoxFilterCSBlobDXIL, BoxFilterCSBlobSPIRV, BoxFilterCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(boxFilter.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            boxFilter.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Raytracing compose. Some GPUs without raytracing can't blend its RGBA32F target (Raspberry Pi V3D, WebGPU).
#   ifndef PLUME_WEBGPU_ENABLED
        if (deviceCapabilities.raytracing) {
            RaytracingComposeDescriptorSet descriptorSet(samplerLibrary);
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            compose.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> pixelShader = device->createShader(CREATE_SHADER_INPUTS(ComposePSBlobDXIL, ComposePSBlobSPIRV, ComposePSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.pipelineLayout = compose.pipelineLayout.get();
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::AlphaBlend();
            pipelineDesc.renderTargetFormat[0] = RenderFormat::R32G32B32A32_FLOAT;
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = pixelShader.get();
            compose.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }
#   endif

        /*
        RT64_LOG_PRINTF("Creating the Im3d pipeline state");
        {
            im3dTriangle.reflection.setupShaders(dxcUtils, { SHADER_COMPILER_BLOB(Im3DVSBlob), SHADER_COMPILER_BLOB(Im3DPSBlob) });
            im3dTriangle.rootSignature.addDescriptorTable(FramebufferRendererDescriptorHeap::Definition);

            im3dPoint.reflection.setupShaders(dxcUtils, { SHADER_COMPILER_BLOB(Im3DVSBlob), SHADER_COMPILER_BLOB(Im3DPSBlob), SHADER_COMPILER_BLOB(Im3DGSPointsBlob) });
            im3dPoint.rootSignature.addDescriptorTable(FramebufferRendererDescriptorHeap::Definition);

            im3dLine.reflection.setupShaders(dxcUtils, { SHADER_COMPILER_BLOB(Im3DVSBlob), SHADER_COMPILER_BLOB(Im3DPSBlob), SHADER_COMPILER_BLOB(Im3DGSLinesBlob) });
            im3dLine.rootSignature.addDescriptorTable(FramebufferRendererDescriptorHeap::Definition);

            // Define the vertex input layout.
            D3D12_INPUT_ELEMENT_DESC inputElementDescs[] =
            {
                { "POSITION_SIZE", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
                { "COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0  }
            };

            // Describe and create the graphics pipeline state object (PSO).
            D3D12_GRAPHICS_PIPELINE_STATE_DESC psoDesc = {};
            setPsoDefaults(psoDesc, alphaBlendDesc, DXGI_FORMAT_R8G8B8A8_UNORM);

            psoDesc.InputLayout = { inputElementDescs, _countof(inputElementDescs) };
            psoDesc.pRootSignature = im3dTriangle.rootSignature.generate(d3dDevice, false, true);
            psoDesc.VS = CD3DX12_SHADER_BYTECODE(Im3DVSBlob, sizeof(Im3DVSBlob));
            psoDesc.PS = CD3DX12_SHADER_BYTECODE(Im3DPSBlob, sizeof(Im3DPSBlob));

            psoDesc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            D3D12_CHECK(d3dDevice->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&im3dTriangle.pipelineState)));

            psoDesc.pRootSignature = im3dPoint.rootSignature.generate(d3dDevice, false, true);
            psoDesc.GS = CD3DX12_SHADER_BYTECODE(Im3DGSPointsBlob, sizeof(Im3DGSPointsBlob));
            psoDesc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
            D3D12_CHECK(d3dDevice->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&im3dPoint.pipelineState)));

            psoDesc.pRootSignature = im3dLine.rootSignature.generate(d3dDevice, false, true);
            psoDesc.GS = CD3DX12_SHADER_BYTECODE(Im3DGSLinesBlob, sizeof(Im3DGSLinesBlob));
            psoDesc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
            D3D12_CHECK(d3dDevice->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&im3dLine.pipelineState)));
        }
        */

        // Idle.
        {
            layoutBuilder.begin();
            layoutBuilder.end();
            idle.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(IdleCSBlobDXIL, IdleCSBlobSPIRV, IdleCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(idle.pipelineLayout.get(), computeShader.get(), 1, 1, 1);
            idle.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Framebuffer changes clear.
        {
            FramebufferClearChangesDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            fbChangesClear.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(FbChangesClearCSBlobDXIL, FbChangesClearCSBlobSPIRV, FbChangesClearCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(fbChangesClear.pipelineLayout.get(), computeShader.get(), 1, 1, 1);
            fbChangesClear.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Framebuffer read any changes and full.
        {
            FramebufferReadChangesDescriptorBufferSet descriptorBufferSet;
            FramebufferReadChangesDescriptorChangesSet descriptorChangesSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::FbCommonCB), RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorBufferSet);
            layoutBuilder.addDescriptorSet(descriptorChangesSet);
            layoutBuilder.end();
            fbReadAnyChanges.pipelineLayout = layoutBuilder.create(device);
            fbReadAnyFull.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> anyChangesShader = device->createShader(CREATE_SHADER_INPUTS(FbReadAnyChangesCSBlobDXIL, FbReadAnyChangesCSBlobSPIRV, FbReadAnyChangesCSBlobMSL, "CSMain", shaderFormat));
            fbReadAnyChanges.pipeline = device->createComputePipeline(RenderComputePipelineDesc(fbReadAnyChanges.pipelineLayout.get(), anyChangesShader.get(), 8, 8, 1));

            std::unique_ptr<RenderShader> fullShader = device->createShader(CREATE_SHADER_INPUTS(FbReadAnyFullCSBlobDXIL, FbReadAnyFullCSBlobSPIRV, FbReadAnyFullCSBlobMSL, "CSMain", shaderFormat));
            fbReadAnyFull.pipeline = device->createComputePipeline(RenderComputePipelineDesc(fbReadAnyFull.pipelineLayout.get(), fullShader.get(), 8, 8, 1));
        }

        // Framebuffer Reinterpretation.
        {
            ReinterpretDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::FbReinterpretCB), RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            fbReinterpret.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = usesHDR
                ? device->createShader(CREATE_SHADER_INPUTS(FbReinterpretCSHDRBlobDXIL, FbReinterpretCSHDRBlobSPIRV, FbReinterpretCSHDRBlobMSL, "CSMain", shaderFormat))
                : device->createShader(CREATE_SHADER_INPUTS(FbReinterpretCSBlobDXIL, FbReinterpretCSBlobSPIRV, FbReinterpretCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(fbReinterpret.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            fbReinterpret.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Framebuffer write color or depth.
        {
            FramebufferWriteDescriptorBufferSet descriptorBufferSet;
            FramebufferWriteDescriptorTextureSet descriptorTextureSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::FbCommonCB), RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorBufferSet);
            layoutBuilder.addDescriptorSet(descriptorTextureSet);
            layoutBuilder.end();
            fbWriteColor.pipelineLayout = layoutBuilder.create(device);
            fbWriteDepth.pipelineLayout = layoutBuilder.create(device);
            fbWriteDepthMS.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> colorShader = device->createShader(CREATE_SHADER_INPUTS(FbWriteColorCSBlobDXIL, FbWriteColorCSBlobSPIRV, FbWriteColorCSBlobMSL, "CSMain", shaderFormat));
            fbWriteColor.pipeline = device->createComputePipeline(RenderComputePipelineDesc(fbWriteColor.pipelineLayout.get(), colorShader.get(), 8, 8, 1));

            std::unique_ptr<RenderShader> depthShader = device->createShader(CREATE_SHADER_INPUTS(FbWriteDepthCSBlobDXIL, FbWriteDepthCSBlobSPIRV, FbWriteDepthCSBlobMSL, "CSMain", shaderFormat));
            fbWriteDepth.pipeline = device->createComputePipeline(RenderComputePipelineDesc(fbWriteDepth.pipelineLayout.get(), depthShader.get(), 8, 8, 1));

            std::unique_ptr<RenderShader> depthShaderMS = device->createShader(CREATE_SHADER_INPUTS(FbWriteDepthCSMSBlobDXIL, FbWriteDepthCSMSBlobSPIRV, FbWriteDepthCSMSBlobMSL, "CSMain", shaderFormat));
            fbWriteDepthMS.pipeline = device->createComputePipeline(RenderComputePipelineDesc(fbWriteDepthMS.pipelineLayout.get(), depthShaderMS.get(), 8, 8, 1));
        }

        // Gaussian filter.
        {
            GaussianFilterDescriptorSet descriptorSet(samplerLibrary);
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 4, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            gaussianFilterRGB3x3.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(GaussianFilterRGB3x3CSBlobDXIL, GaussianFilterRGB3x3CSBlobSPIRV, GaussianFilterRGB3x3CSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(gaussianFilterRGB3x3.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            gaussianFilterRGB3x3.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Histogram average.
        {
            HistogramAverageDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 5, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            histogramAverage.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(HistogramAverageCSBlobDXIL, HistogramAverageCSBlobSPIRV, HistogramAverageCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(histogramAverage.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            histogramAverage.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Histogram clear.
        {
            HistogramClearDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            histogramClear.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(HistogramClearCSBlobDXIL, HistogramClearCSBlobSPIRV, HistogramClearCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(histogramClear.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            histogramClear.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Histogram set.
        {
            HistogramSetDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t), RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            histogramSet.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(HistogramSetCSBlobDXIL, HistogramSetCSBlobSPIRV, HistogramSetCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(histogramSet.pipelineLayout.get(), computeShader.get(), 1, 1, 1);
            histogramSet.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Luminance histogram.
        {
            LuminanceHistogramDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 4, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            luminanceHistogram.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(LuminanceHistogramCSBlobDXIL, LuminanceHistogramCSBlobSPIRV, LuminanceHistogramCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(luminanceHistogram.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            luminanceHistogram.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // RSP Modify.
        {
            RSPModifyDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t), RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            rspModify.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(RSPModifyCSBlobDXIL, RSPModifyCSBlobSPIRV, RSPModifyCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(rspModify.pipelineLayout.get(), computeShader.get(), 64, 1, 1);
            rspModify.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // RSP Process. RSPProcessor transforms on the CPU where its 21 storage buffers don't fit.
        if (deviceCapabilities.maxStorageBuffersPerStage >= 21) {
            RSPProcessDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 4, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            rspProcess.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(RSPProcessCSBlobDXIL, RSPProcessCSBlobSPIRV, RSPProcessCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(rspProcess.pipelineLayout.get(), computeShader.get(), 64, 1, 1);
            rspProcess.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // RSP Smooth Normal.
        {
            RSPSmoothNormalDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 2, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            rspSmoothNormal.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(RSPSmoothNormalCSBlobDXIL, RSPSmoothNormalCSBlobSPIRV, RSPSmoothNormalCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(rspSmoothNormal.pipelineLayout.get(), computeShader.get(), 64, 1, 1);
            rspSmoothNormal.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // RSP World.
        {
            RSPWorldDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 4, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            rspWorld.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(RSPWorldCSBlobDXIL, RSPWorldCSBlobSPIRV, RSPWorldCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(rspWorld.pipelineLayout.get(), computeShader.get(), 64, 1, 1);
            rspWorld.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Texture Copy.
        {
            TextureCopyDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::TextureCopyCB), RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            textureCopy.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> pixelShader = device->createShader(CREATE_SHADER_INPUTS(TextureCopyPSBlobDXIL, TextureCopyPSBlobSPIRV, TextureCopyPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.pipelineLayout = textureCopy.pipelineLayout.get();
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = pixelShader.get();
            textureCopy.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }

        // Texture Decode.
        {
            TextureDecodeDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 8, RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            textureDecode.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(TextureDecodeCSBlobDXIL, TextureDecodeCSBlobSPIRV, TextureDecodeCSBlobMSL, "CSMain", shaderFormat));
            RenderComputePipelineDesc pipelineDesc(textureDecode.pipelineLayout.get(), computeShader.get(), 8, 8, 1);
            textureDecode.pipeline = device->createComputePipeline(pipelineDesc);
        }

        // Video Interface.
        {
            std::unique_ptr<RenderShader> regularShader = device->createShader(CREATE_SHADER_INPUTS(VideoInterfacePSRegularBlobDXIL, VideoInterfacePSRegularBlobSPIRV, VideoInterfacePSRegularBlobMSL, "PSMain", shaderFormat));
            std::unique_ptr<RenderShader> pixelShader = device->createShader(CREATE_SHADER_INPUTS(VideoInterfacePSPixelBlobDXIL, VideoInterfacePSPixelBlobSPIRV, VideoInterfacePSPixelBlobMSL, "PSMain", shaderFormat));

            VideoInterfaceDescriptorSet nearestDescriptorSet(samplerLibrary.nearest.borderBorder.get());
            VideoInterfaceDescriptorSet linearDescriptorSet(samplerLibrary.linear.borderBorder.get());
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::VideoInterfaceCB), RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(nearestDescriptorSet);
            layoutBuilder.end();
            videoInterfaceNearest.pipelineLayout = layoutBuilder.create(device);

            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = regularShader.get();
            pipelineDesc.renderTargetFormat[0] = SwapChainFormat;
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.pipelineLayout = videoInterfaceNearest.pipelineLayout.get();
            videoInterfaceNearest.pipeline = device->createGraphicsPipeline(pipelineDesc);

            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::VideoInterfaceCB), RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(linearDescriptorSet);
            layoutBuilder.end();
            videoInterfaceLinear.pipelineLayout = layoutBuilder.create(device);
            videoInterfacePixel.pipelineLayout = layoutBuilder.create(device);

            pipelineDesc.pipelineLayout = videoInterfaceLinear.pipelineLayout.get();
            videoInterfaceLinear.pipeline = device->createGraphicsPipeline(pipelineDesc);

            pipelineDesc.pixelShader = pixelShader.get();
            pipelineDesc.pipelineLayout = videoInterfacePixel.pipelineLayout.get();
            videoInterfacePixel.pipeline = device->createGraphicsPipeline(pipelineDesc);

            // FXAA reads the presented image back at window size, so it samples with clamped edges.
            std::unique_ptr<RenderShader> fxaaShader = device->createShader(CREATE_SHADER_INPUTS(FxaaPSBlobDXIL, FxaaPSBlobSPIRV, FxaaPSBlobMSL, "PSMain", shaderFormat));
            VideoInterfaceDescriptorSet fxaaDescriptorSet(samplerLibrary.linear.clampClamp.get());
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(float) * 4, RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(fxaaDescriptorSet);
            layoutBuilder.end();
            fxaa.pipelineLayout = layoutBuilder.create(device);
            pipelineDesc.pixelShader = fxaaShader.get();
            pipelineDesc.pipelineLayout = fxaa.pipelineLayout.get();
            fxaa.pipeline = device->createGraphicsPipeline(pipelineDesc);

            // HDR output: the game and overlay layers into the SDR, scRGB or HDR10 swap chain, indexed by colour space.
            std::unique_ptr<RenderShader> hdrShader = device->createShader(CREATE_SHADER_INPUTS(RS64HdrEncodePSBlobDXIL, RS64HdrEncodePSBlobSPIRV, RS64HdrEncodePSBlobMSL, "PSMain", shaderFormat));
            const RenderFormat hdrFormats[3] = { SwapChainFormat, RenderFormat::R16G16B16A16_FLOAT, RenderFormat::R10G10B10A2_UNORM };
            RS64HdrEncodeDescriptorSet hdrSet;
            pipelineDesc.pixelShader = hdrShader.get();
            for (uint32_t i = 0; i < 3; i++) {
                layoutBuilder.begin();
                layoutBuilder.addPushConstant(0, 0, sizeof(interop::RS64HdrCB), RenderShaderStageFlag::PIXEL);
                layoutBuilder.addDescriptorSet(hdrSet);
                layoutBuilder.end();
                rs64HdrEncode[i].pipelineLayout = layoutBuilder.create(device);
                pipelineDesc.renderTargetFormat[0] = hdrFormats[i];
                pipelineDesc.pipelineLayout = rs64HdrEncode[i].pipelineLayout.get();
                rs64HdrEncode[i].pipeline = device->createGraphicsPipeline(pipelineDesc);
            }
        }

        // VR controllers: drawn from the vertex index into the controller layer's RGBA8 images, depth tested against each other and hidden behind the scene.
        {
            RS64VrHandsDescriptorSet handsSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::RS64VrHandsCB), RenderShaderStageFlag::VERTEX);
            layoutBuilder.addDescriptorSet(handsSet);
            layoutBuilder.end();
            rs64VrHands.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> handsVS = device->createShader(CREATE_SHADER_INPUTS(RS64VrHandsVSBlobDXIL, RS64VrHandsVSBlobSPIRV, RS64VrHandsVSBlobMSL, "VSMain", shaderFormat));
            std::unique_ptr<RenderShader> handsPS = device->createShader(CREATE_SHADER_INPUTS(RS64VrHandsPSBlobDXIL, RS64VrHandsPSBlobSPIRV, RS64VrHandsPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.vertexShader = handsVS.get();
            pipelineDesc.pixelShader = handsPS.get();
            pipelineDesc.renderTargetFormat[0] = RenderFormat::R8G8B8A8_UNORM;
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            pipelineDesc.depthEnabled = true;
            pipelineDesc.depthFunction = RenderComparisonFunction::LESS;
            pipelineDesc.depthWriteEnabled = true;
            pipelineDesc.cullMode = RenderCullMode::NONE;
            pipelineDesc.pipelineLayout = rs64VrHands.pipelineLayout.get();
            rs64VrHands.pipeline = device->createGraphicsPipeline(pipelineDesc);

            // The runtime's controller model: one vertex buffer of position and normal.
            static const RenderInputSlot meshSlot(0, sizeof(float) * 6);
            static const RenderInputElement meshElements[2] = {
                RenderInputElement("POSITION", 0, 0, RenderFormat::R32G32B32_FLOAT, 0, 0),
                RenderInputElement("NORMAL", 0, 1, RenderFormat::R32G32B32_FLOAT, 0, sizeof(float) * 3)
            };

            std::unique_ptr<RenderShader> meshVS = device->createShader(CREATE_SHADER_INPUTS(RS64VrHandsMeshVSBlobDXIL, RS64VrHandsMeshVSBlobSPIRV, RS64VrHandsMeshVSBlobMSL, "VSMain", shaderFormat));
            pipelineDesc.vertexShader = meshVS.get();
            pipelineDesc.inputSlots = &meshSlot;
            pipelineDesc.inputSlotsCount = 1;
            pipelineDesc.inputElements = meshElements;
            pipelineDesc.inputElementsCount = 2;
            layoutBuilder.begin(false, true);
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::RS64VrHandsCB), RenderShaderStageFlag::VERTEX);
            layoutBuilder.addDescriptorSet(handsSet);
            layoutBuilder.end();
            rs64VrHandsMesh.pipelineLayout = layoutBuilder.create(device);
            pipelineDesc.pipelineLayout = rs64VrHandsMesh.pipelineLayout.get();
            rs64VrHandsMesh.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }
    }

    void ShaderLibrary::setupMultisamplingShaders(RenderInterface *rhi, RenderDevice *device, const RenderMultisampling &multisampling) {
        assert(rhi != nullptr);
        assert(device != nullptr);

        // Retrieve the shader format used by the RHI.
        const RenderInterfaceCapabilities interfaceCapabilities = rhi->getCapabilities();
        const RenderDeviceCapabilities deviceCapabilities = device->getCapabilities();
        const RenderShaderFormat shaderFormat = interfaceCapabilities.shaderFormat;
        RenderPipelineLayoutBuilder layoutBuilder;

        // Create shaders shared across all pipelines.
        std::unique_ptr<RenderShader> fullScreenVertexShader = device->createShader(CREATE_SHADER_INPUTS(FullScreenVSBlobDXIL, FullScreenVSBlobSPIRV, FullScreenVSBlobMSL, "VSMain", shaderFormat));

        // Select shader blobs based on sample count.
        const void *TextureResolvePSBlob = nullptr;
        const void *RtCopyDepthToColorPSBlob = nullptr;
        const void *RtCopyDepthToColorPSMSBlob = nullptr;
        const void *RtCopyColorToDepthPSBlob = nullptr;
        const void *RtCopyColorToDepthPSMSBlob = nullptr;
        uint32_t TextureResolvePSBlobSize = 0;
        uint32_t RtCopyDepthToColorPSBlobSize = 0;
        uint32_t RtCopyDepthToColorPSMSBlobSize = 0;
        uint32_t RtCopyColorToDepthPSBlobSize = 0;
        uint32_t RtCopyColorToDepthPSMSBlobSize = 0;
#   ifdef _WIN32
        if (shaderFormat == RenderShaderFormat::DXIL) {
            RtCopyDepthToColorPSBlob = RtCopyDepthToColorPSBlobDXIL;
            RtCopyDepthToColorPSBlobSize = std::size(RtCopyDepthToColorPSBlobDXIL);
            RtCopyColorToDepthPSBlob = RtCopyColorToDepthPSBlobDXIL;
            RtCopyColorToDepthPSBlobSize = std::size(RtCopyColorToDepthPSBlobDXIL);

            switch (multisampling.sampleCount) {
            case RenderSampleCount::COUNT_2:
                TextureResolvePSBlob = TextureResolveSamples2XPSBlobDXIL;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples2XPSBlobDXIL);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor2XPSBlobDXIL;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor2XPSBlobDXIL);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth2XPSBlobDXIL;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth2XPSBlobDXIL);
                break;
            case RenderSampleCount::COUNT_4:
                TextureResolvePSBlob = TextureResolveSamples4XPSBlobDXIL;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples4XPSBlobDXIL);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor4XPSBlobDXIL;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor4XPSBlobDXIL);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth4XPSBlobDXIL;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth4XPSBlobDXIL);
                break;
            case RenderSampleCount::COUNT_8:
                TextureResolvePSBlob = TextureResolveSamples8XPSBlobDXIL;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples8XPSBlobDXIL);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor8XPSBlobDXIL;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor8XPSBlobDXIL);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth8XPSBlobDXIL;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth8XPSBlobDXIL);
                break;
            }
        }
        else
#   endif
#   if defined(__APPLE__)
        if (shaderFormat == RenderShaderFormat::METAL) {
            RtCopyDepthToColorPSBlob = RtCopyDepthToColorPSBlobMSL;
            RtCopyDepthToColorPSBlobSize = std::size(RtCopyDepthToColorPSBlobMSL);
            RtCopyColorToDepthPSBlob = RtCopyColorToDepthPSBlobMSL;
            RtCopyColorToDepthPSBlobSize = std::size(RtCopyColorToDepthPSBlobMSL);

            switch (multisampling.sampleCount) {
            case RenderSampleCount::COUNT_2:
                TextureResolvePSBlob = TextureResolveSamples2XPSBlobMSL;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples2XPSBlobMSL);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor2XPSBlobMSL;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor2XPSBlobMSL);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth2XPSBlobMSL;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth2XPSBlobMSL);
                break;
            case RenderSampleCount::COUNT_4:
                TextureResolvePSBlob = TextureResolveSamples4XPSBlobMSL;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples4XPSBlobMSL);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor4XPSBlobMSL;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor4XPSBlobMSL);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth4XPSBlobMSL;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth4XPSBlobMSL);
                break;
            case RenderSampleCount::COUNT_8:
                TextureResolvePSBlob = TextureResolveSamples8XPSBlobMSL;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples8XPSBlobMSL);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor8XPSBlobMSL;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor8XPSBlobMSL);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth8XPSBlobMSL;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth8XPSBlobMSL);
                break;
            }
        }
        else
#   endif
        if (shaderFormat == RenderShaderFormat::SPIRV) {
            RtCopyDepthToColorPSBlob = RtCopyDepthToColorPSBlobSPIRV;
            RtCopyDepthToColorPSBlobSize = std::size(RtCopyDepthToColorPSBlobSPIRV);
            RtCopyColorToDepthPSBlob = RtCopyColorToDepthPSBlobSPIRV;
            RtCopyColorToDepthPSBlobSize = std::size(RtCopyColorToDepthPSBlobSPIRV);

            switch (multisampling.sampleCount) {
            case RenderSampleCount::COUNT_2:
                TextureResolvePSBlob = TextureResolveSamples2XPSBlobSPIRV;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples2XPSBlobSPIRV);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor2XPSBlobSPIRV;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor2XPSBlobSPIRV);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth2XPSBlobSPIRV;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth2XPSBlobSPIRV);
                break;
            case RenderSampleCount::COUNT_4:
                TextureResolvePSBlob = TextureResolveSamples4XPSBlobSPIRV;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples4XPSBlobSPIRV);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor4XPSBlobSPIRV;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor4XPSBlobSPIRV);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth4XPSBlobSPIRV;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth4XPSBlobSPIRV);
                break;
            case RenderSampleCount::COUNT_8:
                TextureResolvePSBlob = TextureResolveSamples8XPSBlobSPIRV;
                TextureResolvePSBlobSize = std::size(TextureResolveSamples8XPSBlobSPIRV);
                RtCopyDepthToColorPSMSBlob = RtCopyDepthToColor8XPSBlobSPIRV;
                RtCopyDepthToColorPSMSBlobSize = std::size(RtCopyDepthToColor8XPSBlobSPIRV);
                RtCopyColorToDepthPSMSBlob = RtCopyColorToDepth8XPSBlobSPIRV;
                RtCopyColorToDepthPSMSBlobSize = std::size(RtCopyColorToDepth8XPSBlobSPIRV);
                break;
            }
        }
        else {
            assert(false && "Unknown shader format.");
        }

        // Framebuffer changes draw color and depth.
        {
            FramebufferDrawChangesDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(uint32_t) * 2, RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            fbChangesDrawColor.pipelineLayout = layoutBuilder.create(device);
            fbChangesDrawDepth.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> colorShader = device->createShader(CREATE_SHADER_INPUTS(FbChangesDrawColorPSBlobDXIL, FbChangesDrawColorPSBlobSPIRV, FbChangesDrawColorPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.pipelineLayout = fbChangesDrawColor.pipelineLayout.get();
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = colorShader.get();
            pipelineDesc.multisampling = multisampling;
            fbChangesDrawColor.pipeline = device->createGraphicsPipeline(pipelineDesc);

            std::unique_ptr<RenderShader> depthShader = device->createShader(CREATE_SHADER_INPUTS(FbChangesDrawDepthPSBlobDXIL, FbChangesDrawDepthPSBlobSPIRV, FbChangesDrawDepthPSBlobMSL, "PSMain", shaderFormat));
            pipelineDesc.pipelineLayout = fbChangesDrawDepth.pipelineLayout.get();
            pipelineDesc.pixelShader = depthShader.get();
            pipelineDesc.depthEnabled = true;
            pipelineDesc.depthFunction = RenderComparisonFunction::ALWAYS;
            pipelineDesc.depthWriteEnabled = true;
            pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            fbChangesDrawDepth.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }

        setupRS64Shaders(device, multisampling, shaderFormat, fullScreenVertexShader.get());

        // Copy color to depth and depth to color.
        {
            RenderTargetCopyDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::RenderTargetCopyCB), RenderShaderStageFlag::PIXEL);
            layoutBuilder.end();
            rtCopyDepthToColor.pipelineLayout = layoutBuilder.create(device);
            rtCopyDepthToColorMS.pipelineLayout = layoutBuilder.create(device);
            rtCopyColorToDepth.pipelineLayout = layoutBuilder.create(device);
            rtCopyColorToDepthMS.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> depthToColorShader = device->createShader(RtCopyDepthToColorPSBlob, RtCopyDepthToColorPSBlobSize, "PSMain", shaderFormat);
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pipelineLayout = rtCopyDepthToColor.pipelineLayout.get();
            pipelineDesc.pixelShader = depthToColorShader.get();
            rtCopyDepthToColor.pipeline = device->createGraphicsPipeline(pipelineDesc);

            if (RtCopyDepthToColorPSMSBlob != nullptr) {
                std::unique_ptr<RenderShader> depthToColorMSShader = device->createShader(RtCopyDepthToColorPSMSBlob, RtCopyDepthToColorPSMSBlobSize, "PSMain", shaderFormat);
                pipelineDesc.pixelShader = depthToColorMSShader.get();
                pipelineDesc.multisampling = multisampling;
                rtCopyDepthToColorMS.pipeline = device->createGraphicsPipeline(pipelineDesc);
            }

            std::unique_ptr<RenderShader> colorToDepthShader = device->createShader(RtCopyColorToDepthPSBlob, RtCopyColorToDepthPSBlobSize, "PSMain", shaderFormat);
            pipelineDesc.depthEnabled = true;
            pipelineDesc.depthFunction = RenderComparisonFunction::ALWAYS;
            pipelineDesc.depthWriteEnabled = true;
            pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            pipelineDesc.pipelineLayout = rtCopyColorToDepth.pipelineLayout.get();
            pipelineDesc.pixelShader = colorToDepthShader.get();
            pipelineDesc.multisampling = RenderMultisampling();
            rtCopyColorToDepth.pipeline = device->createGraphicsPipeline(pipelineDesc);

            if (RtCopyColorToDepthPSMSBlob != nullptr) {
                std::unique_ptr<RenderShader> colorToDepthMSShader = device->createShader(RtCopyColorToDepthPSMSBlob, RtCopyColorToDepthPSMSBlobSize, "PSMain", shaderFormat);
                pipelineDesc.pixelShader = colorToDepthMSShader.get();
                pipelineDesc.multisampling = multisampling;
                rtCopyColorToDepthMS.pipeline = device->createGraphicsPipeline(pipelineDesc);
            }
        }

        // Post process.
        {
            PostProcessDescriptorSet descriptorSet(samplerLibrary);
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            postProcess.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> pixelShader = device->createShader(CREATE_SHADER_INPUTS(PostProcessPSBlobDXIL, PostProcessPSBlobSPIRV, PostProcessPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.pipelineLayout = postProcess.pipelineLayout.get();
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::AlphaBlend();
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = pixelShader.get();
            pipelineDesc.multisampling = multisampling;
            postProcess.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }
        
        // Raytracing debug. DebugPS reads the RT bindings of the common set, which only raytracing devices have.
#   ifndef PLUME_WEBGPU_ENABLED
        if (deviceCapabilities.raytracing) {
            FramebufferRendererDescriptorCommonSet descriptorCommonSet(samplerLibrary, deviceCapabilities.raytracing);
            FramebufferRendererDescriptorTextureSet descriptorTextureSet;
            FramebufferRendererDescriptorFramebufferSet descriptorFramebufferSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorCommonSet);
            layoutBuilder.addDescriptorSet(descriptorTextureSet);
            layoutBuilder.addDescriptorSet(descriptorTextureSet);
            layoutBuilder.addDescriptorSet(descriptorFramebufferSet);
            layoutBuilder.end();
            debug.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> pixelShader = device->createShader(CREATE_SHADER_INPUTS(DebugPSBlobDXIL, DebugPSBlobSPIRV, DebugPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.pipelineLayout = debug.pipelineLayout.get();
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::AlphaBlend();
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = pixelShader.get();
            pipelineDesc.multisampling = multisampling;
            debug.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }
#   endif

        // RSP Vertex Test Z.
        {
            RSPVertexTestZDescriptorSet descriptorTestSet;
            FramebufferRendererDescriptorFramebufferSet descriptorFramebufferSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::RSPVertexTestZCB), RenderShaderStageFlag::COMPUTE);
            layoutBuilder.addDescriptorSet(descriptorTestSet);
            layoutBuilder.addDescriptorSet(descriptorFramebufferSet);
            layoutBuilder.end();
            rspVertexTestZ.pipelineLayout = layoutBuilder.create(device);
            rspVertexTestZMS.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> computeShader = device->createShader(CREATE_SHADER_INPUTS(RSPVertexTestZCSBlobDXIL, RSPVertexTestZCSBlobSPIRV, RSPVertexTestZCSBlobMSL, "CSMain", shaderFormat));
            rspVertexTestZ.pipeline = device->createComputePipeline(RenderComputePipelineDesc(rspVertexTestZ.pipelineLayout.get(), computeShader.get(), 1, 1, 1));

            std::unique_ptr<RenderShader> computeShaderMS = device->createShader(CREATE_SHADER_INPUTS(RSPVertexTestZCSMSBlobDXIL, RSPVertexTestZCSMSBlobSPIRV, RSPVertexTestZCSMSBlobMSL, "CSMain", shaderFormat));
            rspVertexTestZMS.pipeline = device->createComputePipeline(RenderComputePipelineDesc(rspVertexTestZMS.pipelineLayout.get(), computeShaderMS.get(), 1, 1, 1));
        }

        // Texture Resolve.
        if (TextureResolvePSBlob != nullptr) {
            TextureCopyDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::TextureCopyCB), RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            textureResolve.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> pixelShader = device->createShader(TextureResolvePSBlob, TextureResolvePSBlobSize, "PSMain", shaderFormat);
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.pipelineLayout = textureResolve.pipelineLayout.get();
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader.get();
            pipelineDesc.pixelShader = pixelShader.get();
            textureResolve.pipeline = device->createGraphicsPipeline(pipelineDesc);
        }
    }

    // The RS64 passes: the whole-map terrain, the point lights and, on devices with ray queries, the traced shadow, fog and reflection passes.
    void ShaderLibrary::setupRS64Shaders(RenderDevice *device, const RenderMultisampling &multisampling, RenderShaderFormat shaderFormat, const RenderShader *fullScreenVertexShader) {
        RenderPipelineLayoutBuilder layoutBuilder;

        // RS64 whole-map terrain: the vertex shader builds the map lattice; depth tested and written like the game's terrain records.
        {
            RS64TerrainDescriptorSet descriptorSet(samplerLibrary);
            layoutBuilder.begin();
            layoutBuilder.addPushConstant(0, 0, sizeof(interop::RS64TerrainCB), RenderShaderStageFlag::VERTEX | RenderShaderStageFlag::PIXEL);
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            rs64Terrain.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> terrainVS = device->createShader(CREATE_SHADER_INPUTS(RS64TerrainVSBlobDXIL, RS64TerrainVSBlobSPIRV, RS64TerrainVSBlobMSL, "VSMain", shaderFormat));
            std::unique_ptr<RenderShader> terrainPS = device->createShader(CREATE_SHADER_INPUTS(RS64TerrainPSBlobDXIL, RS64TerrainPSBlobSPIRV, RS64TerrainPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = terrainVS.get();
            pipelineDesc.pixelShader = terrainPS.get();
            pipelineDesc.multisampling = multisampling;
            pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            pipelineDesc.depthEnabled = true;
            pipelineDesc.depthFunction = RenderComparisonFunction::LESS;
            pipelineDesc.depthWriteEnabled = true;
            pipelineDesc.cullMode = RenderCullMode::NONE;
            pipelineDesc.pipelineLayout = rs64Terrain.pipelineLayout.get();
            rs64Terrain.pipeline = device->createGraphicsPipeline(pipelineDesc);

            // The water draw blends over the ground, fading in from the shoreline.
            pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::AlphaBlend();
            rs64TerrainWater.pipeline = device->createGraphicsPipeline(pipelineDesc);

#   ifndef __APPLE__

            // With the bindless texture cache (not texture slots), variants that also sample texture pack replacements from it (set 1).
            if (!textureSlots) {
                FramebufferRendererDescriptorTextureSet textureSet;
                layoutBuilder.begin();
                layoutBuilder.addPushConstant(0, 0, sizeof(interop::RS64TerrainCB), RenderShaderStageFlag::VERTEX | RenderShaderStageFlag::PIXEL);
                layoutBuilder.addDescriptorSet(descriptorSet);
                layoutBuilder.addDescriptorSet(textureSet);
                layoutBuilder.end();
                rs64TerrainPacks.pipelineLayout = layoutBuilder.create(device);

                std::unique_ptr<RenderShader> packsPS = device->createShader(CREATE_SHADER_INPUTS(RS64TerrainPSPacksBlobDXIL, RS64TerrainPSPacksBlobSPIRV, RS64TerrainPSPacksBlobSPIRV, "PSMain", shaderFormat));
                pipelineDesc.pixelShader = packsPS.get();
                pipelineDesc.pipelineLayout = rs64TerrainPacks.pipelineLayout.get();
                pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
                rs64TerrainPacks.pipeline = device->createGraphicsPipeline(pipelineDesc);
                pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::AlphaBlend();
                rs64TerrainWaterPacks.pipeline = device->createGraphicsPipeline(pipelineDesc);
            }

#   endif
        }

        // RS64 dynamic point lights: full-screen pass reading depth, drawn while the depth target is bound read-only.
        {
            RS64LightsDescriptorSet descriptorSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(descriptorSet);
            layoutBuilder.end();
            rs64Lights.pipelineLayout = layoutBuilder.create(device);
            rs64LightsDebug.pipelineLayout = layoutBuilder.create(device);

            std::unique_ptr<RenderShader> lightsShader = device->createShader(CREATE_SHADER_INPUTS(RS64LightsPSBlobDXIL, RS64LightsPSBlobSPIRV, RS64LightsPSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc pipelineDesc;
            pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
            pipelineDesc.renderTargetCount = 1;
            pipelineDesc.vertexShader = fullScreenVertexShader;
            pipelineDesc.pixelShader = lightsShader.get();
            pipelineDesc.multisampling = multisampling;
            pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
            pipelineDesc.depthEnabled = false;
            pipelineDesc.depthWriteEnabled = false;

            // Tint the prelit colour: result = dst * src + dst.
            RenderBlendDesc tint = RenderBlendDesc::Copy();
            tint.blendEnabled = true;
            tint.srcBlend = RenderBlend::DEST_COLOR;
            tint.dstBlend = RenderBlend::ONE;
            tint.blendOp = RenderBlendOperation::ADD;
            tint.srcBlendAlpha = RenderBlend::ZERO;
            tint.dstBlendAlpha = RenderBlend::ONE;
            tint.blendOpAlpha = RenderBlendOperation::ADD;
            pipelineDesc.renderTargetBlend[0] = tint;
            pipelineDesc.pipelineLayout = rs64Lights.pipelineLayout.get();
            rs64Lights.pipeline = device->createGraphicsPipeline(pipelineDesc);

            RenderBlendDesc over = RenderBlendDesc::Copy();
            over.blendEnabled = true;
            over.srcBlend = RenderBlend::SRC_ALPHA;
            over.dstBlend = RenderBlend::INV_SRC_ALPHA;
            over.blendOp = RenderBlendOperation::ADD;
            over.srcBlendAlpha = RenderBlend::ZERO;
            over.dstBlendAlpha = RenderBlend::ONE;
            over.blendOpAlpha = RenderBlendOperation::ADD;
            pipelineDesc.renderTargetBlend[0] = over;
            pipelineDesc.pipelineLayout = rs64LightsDebug.pipelineLayout.get();
            rs64LightsDebug.pipeline = device->createGraphicsPipeline(pipelineDesc);

            // Half-resolution light pass into its own float target (distance code in alpha), then added to the frame with the tint blend.
            RenderGraphicsPipelineDesc halfDesc = pipelineDesc;
            halfDesc.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
            halfDesc.multisampling = RenderMultisampling();
            halfDesc.depthTargetFormat = RenderFormat::UNKNOWN;
            halfDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
            rs64LightsHalf.pipelineLayout = layoutBuilder.create(device);
            halfDesc.pipelineLayout = rs64LightsHalf.pipelineLayout.get();
            rs64LightsHalf.pipeline = device->createGraphicsPipeline(halfDesc);

            RS64LightsUpsampleDescriptorSet upsampleSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(upsampleSet);
            layoutBuilder.end();
            rs64LightsUpsample.pipelineLayout = layoutBuilder.create(device);
            std::unique_ptr<RenderShader> upsampleShader = device->createShader(CREATE_SHADER_INPUTS(RS64LightsUpsamplePSBlobDXIL, RS64LightsUpsamplePSBlobSPIRV, RS64LightsUpsamplePSBlobMSL, "PSMain", shaderFormat));
            pipelineDesc.pixelShader = upsampleShader.get();
            pipelineDesc.renderTargetBlend[0] = tint;
            pipelineDesc.pipelineLayout = rs64LightsUpsample.pipelineLayout.get();
            rs64LightsUpsample.pipeline = device->createGraphicsPipeline(pipelineDesc);

            // Under MSAA the RS64 passes read sample 0 of the depth target from an R32F copy.
            RenderTargetCopyDescriptorSet resolveSet;
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(resolveSet);
            layoutBuilder.end();
            rs64DepthResolve.pipelineLayout = layoutBuilder.create(device);
            std::unique_ptr<RenderShader> resolveShader = device->createShader(CREATE_SHADER_INPUTS(RS64DepthResolvePSBlobDXIL, RS64DepthResolvePSBlobSPIRV, RS64DepthResolvePSBlobMSL, "PSMain", shaderFormat));
            RenderGraphicsPipelineDesc resolveDesc = halfDesc;
            resolveDesc.renderTargetFormat[0] = RenderFormat::R32_FLOAT;
            resolveDesc.pixelShader = resolveShader.get();
            resolveDesc.pipelineLayout = rs64DepthResolve.pipelineLayout.get();
            rs64DepthResolve.pipeline = device->createGraphicsPipeline(resolveDesc);

            // VR: the single-sampled form, for copying each eye's scene depth when MSAA is off.
            std::unique_ptr<RenderShader> copyShader = device->createShader(CREATE_SHADER_INPUTS(RS64DepthCopyPSBlobDXIL, RS64DepthCopyPSBlobSPIRV, RS64DepthCopyPSBlobMSL, "PSMain", shaderFormat));
            resolveDesc.pixelShader = copyShader.get();
            rs64DepthCopy.pipelineLayout = layoutBuilder.create(device);
            resolveDesc.pipelineLayout = rs64DepthCopy.pipelineLayout.get();
            rs64DepthCopy.pipeline = device->createGraphicsPipeline(resolveDesc);
        }

        // RS64 traced passes: inline RayQuery against the per-frame scene, only on devices with ray queries.
        RS64TracedInputs tracedInputs;
        tracedInputs.device = device;
        tracedInputs.shaderFormat = shaderFormat;
        tracedInputs.multisampling = multisampling;
        tracedInputs.usesHDR = usesHDR;
        tracedInputs.samplerLibrary = &samplerLibrary;
        rs64Traced->reset(tracedInputs);
    }

    // RS64TracedBuild

    RS64TracedBuild::RS64TracedBuild(ShaderLibrary &library) : library(library) { }

    RS64TracedBuild::~RS64TracedBuild() {
        {
            const std::scoped_lock lock(mutex);
            generation++;
        }

        // shortcut: a compile can't be cancelled, so this waits for the current one. Quitting never gets here (_Exit), only a lost device does.
        if (thread.joinable()) {
            thread.join();
        }
    }

    void RS64TracedBuild::reset(const RS64TracedInputs &inputs) {
        const std::scoped_lock lock(mutex);
        this->inputs = inputs;
        generation++;
        started = false;
        finished = false;
        waited = false;
        lightsReady = false;
        fogReady = false;
        shadowsReady = false;
        static_cast<RS64TracedLights &>(library) = RS64TracedLights();
        static_cast<RS64TracedFog &>(library) = RS64TracedFog();
        static_cast<RS64TracedShadows &>(library) = RS64TracedShadows();
    }

    void RS64TracedBuild::start() {
        const std::scoped_lock lock(mutex);
        startLocked();
    }

    void RS64TracedBuild::startLocked() {
        if (started) {
            return;
        }

        started = true;

        // A dropped build still in the driver finishes first, so two never compile at once.
        thread = std::thread([this, inputs = inputs, buildGeneration = generation, previous = std::move(thread)]() mutable {
            if (previous.joinable()) {
                previous.join();
            }

            run(inputs, buildGeneration);
        });
    }

    void RS64TracedBuild::request() {
        if (waited) {
            return;
        }

        std::unique_lock<std::mutex> lock(mutex);
        startLocked();
        finishedCondition.wait_for(lock, std::chrono::seconds(3), [this]() { return finished; });
        waited = true;
    }

    bool RS64TracedBuild::busy() {
        const std::scoped_lock lock(mutex);
        return started && !finished;
    }

    void RS64TracedBuild::run(RS64TracedInputs inputs, uint32_t buildGeneration) {
        Thread::setCurrentThreadName("RT64 Traced");

        const auto startTime = std::chrono::steady_clock::now();

        // Hands a built group to the library, unless the build was dropped meanwhile.
        auto buildGroup = [&](auto &target, std::atomic<bool> &ready) {
            {
                const std::scoped_lock lock(mutex);
                if (buildGeneration != generation) {
                    return false;
                }
            }

            std::decay_t<decltype(target)> group;
            group.build(inputs);

            const std::scoped_lock lock(mutex);
            if (buildGeneration != generation) {
                return false;
            }

            target = std::move(group);
            ready = true;
            return true;
        };

        std::unique_ptr<RenderShader> fullScreenVertexShader = inputs.device->createShader(CREATE_SHADER_INPUTS(FullScreenVSBlobDXIL, FullScreenVSBlobSPIRV, FullScreenVSBlobMSL, "VSMain", inputs.shaderFormat));
        inputs.fullScreenVertexShader = fullScreenVertexShader.get();

        // Smallest shaders first: the sun shadows are the ones a slow driver can spend minutes on.
        if (!buildGroup(static_cast<RS64TracedLights &>(library), lightsReady) || !buildGroup(static_cast<RS64TracedFog &>(library), fogReady)
            || !buildGroup(static_cast<RS64TracedShadows &>(library), shadowsReady)) {
            return;
        }

        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
        std::fprintf(stderr, "[RT64] ray tracing shaders built in %.1f s\n", seconds);

        {
            const std::scoped_lock lock(mutex);
            if (buildGeneration == generation) {
                finished = true;
                finishedCondition.notify_all();
            }
        }

        inputs.device->savePipelineCache();
    }

    // Sets 0-2 = raster common + bindless textures (cutout alpha test), set 3 = RS64 traced resources.
    std::unique_ptr<RenderPipelineLayout> RS64TracedInputs::createLayout() const {
        FramebufferRendererDescriptorCommonSet commonSet(*samplerLibrary, device->getCapabilities().raytracing);
        FramebufferRendererDescriptorTextureSet textureSet;
        RS64TracedDescriptorSet tracedSet;
        RenderPipelineLayoutBuilder layoutBuilder;
        layoutBuilder.begin();
        layoutBuilder.addDescriptorSet(commonSet);
        layoutBuilder.addDescriptorSet(textureSet);
        layoutBuilder.addDescriptorSet(textureSet);
        layoutBuilder.addDescriptorSet(tracedSet);
        layoutBuilder.end();
        return layoutBuilder.create(device);
    }

    RenderGraphicsPipelineDesc RS64TracedInputs::createPassDesc() const {
        RenderGraphicsPipelineDesc pipelineDesc;
        pipelineDesc.renderTargetFormat[0] = RenderTarget::colorBufferFormat(usesHDR);
        pipelineDesc.renderTargetCount = 1;
        pipelineDesc.vertexShader = fullScreenVertexShader;
        pipelineDesc.multisampling = multisampling;
        pipelineDesc.depthTargetFormat = RenderFormat::D32_FLOAT;
        pipelineDesc.depthEnabled = false;
        pipelineDesc.depthWriteEnabled = false;
        return pipelineDesc;
    }

    void RS64TracedShadows::build(const RS64TracedInputs &inputs) {
#   ifndef __APPLE__
        RenderDevice *device = inputs.device;
        const RenderShaderFormat shaderFormat = inputs.shaderFormat;
        RenderPipelineLayoutBuilder layoutBuilder;
        rs64Shadows.pipelineLayout = inputs.createLayout();
        rs64ShadowsDebug.pipelineLayout = inputs.createLayout();

        std::unique_ptr<RenderShader> shadowsShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowsPSBlobDXIL, RS64ShadowsPSBlobSPIRV, RS64ShadowsPSBlobSPIRV, "PSMain", shaderFormat));
        RenderGraphicsPipelineDesc pipelineDesc = inputs.createPassDesc();
        pipelineDesc.pixelShader = shadowsShader.get();

        // Darken: result = dst * src.
        RenderBlendDesc darken = RenderBlendDesc::Copy();
        darken.blendEnabled = true;
        darken.srcBlend = RenderBlend::ZERO;
        darken.dstBlend = RenderBlend::SRC_COLOR;
        darken.blendOp = RenderBlendOperation::ADD;
        darken.srcBlendAlpha = RenderBlend::ZERO;
        darken.dstBlendAlpha = RenderBlend::ONE;
        darken.blendOpAlpha = RenderBlendOperation::ADD;
        pipelineDesc.renderTargetBlend[0] = darken;
        pipelineDesc.pipelineLayout = rs64Shadows.pipelineLayout.get();
        rs64Shadows.pipeline = device->createGraphicsPipeline(pipelineDesc);

        pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        pipelineDesc.pipelineLayout = rs64ShadowsDebug.pipelineLayout.get();
        rs64ShadowsDebug.pipeline = device->createGraphicsPipeline(pipelineDesc);

        // Soft shadows: trace into an RGBA16F mask (shadow, blur radius, view distance), blur H into a ping texture, blur V and darken the colour target.
        rs64ShadowsSoft.pipelineLayout = inputs.createLayout();
        std::unique_ptr<RenderShader> softShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowsSoftPSBlobDXIL, RS64ShadowsSoftPSBlobSPIRV, RS64ShadowsSoftPSBlobSPIRV, "PSMain", shaderFormat));
        RenderGraphicsPipelineDesc maskDesc = pipelineDesc;
        maskDesc.pixelShader = softShader.get();
        // Three targets: mask (shadow, radius, distance code, AO), indirect light (GI + reflections rgb) and the horizon mirror's (RS64TraceOut).
        maskDesc.renderTargetCount = 3;
        maskDesc.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
        maskDesc.renderTargetFormat[1] = RenderFormat::R16G16B16A16_FLOAT;
        maskDesc.renderTargetFormat[2] = RenderFormat::R32G32B32A32_FLOAT;
        maskDesc.multisampling = RenderMultisampling();
        maskDesc.depthTargetFormat = RenderFormat::UNKNOWN;
        maskDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        maskDesc.renderTargetBlend[1] = RenderBlendDesc::Copy();
        maskDesc.renderTargetBlend[2] = RenderBlendDesc::Copy();
        maskDesc.pipelineLayout = rs64ShadowsSoft.pipelineLayout.get();
        rs64ShadowsSoft.pipeline = device->createGraphicsPipeline(maskDesc);
        maskDesc.renderTargetCount = 2;

        RS64ShadowBlurDescriptorSet blurSet;
        auto blurLayout = [&]() {
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(blurSet);
            layoutBuilder.end();
            return layoutBuilder.create(device);
        };
        rs64ShadowBlurH.pipelineLayout = blurLayout();
        rs64ShadowBlurV.pipelineLayout = blurLayout();
        rs64ShadowBlurVDebug.pipelineLayout = blurLayout();
        rs64ShadowBlurWater.pipelineLayout = blurLayout();
        std::unique_ptr<RenderShader> blurHShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowBlurPSBlobDXIL, RS64ShadowBlurPSBlobSPIRV, RS64ShadowBlurPSBlobSPIRV, "PSMain", shaderFormat));
        std::unique_ptr<RenderShader> blurVShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowBlurVPSBlobDXIL, RS64ShadowBlurVPSBlobSPIRV, RS64ShadowBlurVPSBlobSPIRV, "PSMain", shaderFormat));
        maskDesc.pixelShader = blurHShader.get();
        maskDesc.pipelineLayout = rs64ShadowBlurH.pipelineLayout.get();
        rs64ShadowBlurH.pipeline = device->createGraphicsPipeline(maskDesc);
        // Temporal accumulation of AO and indirect light, between the trace and the H blur (same two targets).
        RS64ShadowTemporalDescriptorSet temporalSet;
        layoutBuilder.begin();
        layoutBuilder.addDescriptorSet(temporalSet);
        layoutBuilder.end();
        rs64ShadowTemporal.pipelineLayout = layoutBuilder.create(device);
        std::unique_ptr<RenderShader> temporalShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowTemporalPSBlobDXIL, RS64ShadowTemporalPSBlobSPIRV, RS64ShadowTemporalPSBlobSPIRV, "PSMain", shaderFormat));
        maskDesc.pixelShader = temporalShader.get();
        maskDesc.pipelineLayout = rs64ShadowTemporal.pipelineLayout.get();
        rs64ShadowTemporal.pipeline = device->createGraphicsPipeline(maskDesc);
        // Compose: result = dst * src + dst * srcA = dst * dark * (1 + indirect), see rs64lights::composeFactor.
        RenderBlendDesc compose = RenderBlendDesc::Copy();
        compose.blendEnabled = true;
        compose.srcBlend = RenderBlend::DEST_COLOR;
        compose.dstBlend = RenderBlend::SRC_ALPHA;
        compose.blendOp = RenderBlendOperation::ADD;
        compose.srcBlendAlpha = RenderBlend::ZERO;
        compose.dstBlendAlpha = RenderBlend::ONE;
        compose.blendOpAlpha = RenderBlendOperation::ADD;
        RenderGraphicsPipelineDesc compDesc = pipelineDesc;
        compDesc.pixelShader = blurVShader.get();
        compDesc.renderTargetBlend[0] = compose;
        compDesc.pipelineLayout = rs64ShadowBlurV.pipelineLayout.get();
        rs64ShadowBlurV.pipeline = device->createGraphicsPipeline(compDesc);

        // Water reflections: added after the compose (result = dst + src), as an absolute colour the UNORM compose factors cannot carry.
        std::unique_ptr<RenderShader> blurWaterShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowBlurWaterPSBlobDXIL, RS64ShadowBlurWaterPSBlobSPIRV, RS64ShadowBlurWaterPSBlobSPIRV, "PSMain", shaderFormat));
        RenderBlendDesc add = compose;
        add.srcBlend = RenderBlend::ONE;
        add.dstBlend = RenderBlend::ONE;
        compDesc.pixelShader = blurWaterShader.get();
        compDesc.renderTargetBlend[0] = add;
        compDesc.pipelineLayout = rs64ShadowBlurWater.pipelineLayout.get();
        rs64ShadowBlurWater.pipeline = device->createGraphicsPipeline(compDesc);
        compDesc.pixelShader = blurVShader.get();
        compDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        compDesc.pipelineLayout = rs64ShadowBlurVDebug.pipelineLayout.get();
        rs64ShadowBlurVDebug.pipeline = device->createGraphicsPipeline(compDesc);

        // HDR sun visibility into the emissive mask's alpha (same format and samples as the colour target), its glow rgb kept.
        std::unique_ptr<RenderShader> blurSunShader = device->createShader(CREATE_SHADER_INPUTS(RS64ShadowBlurSunPSBlobDXIL, RS64ShadowBlurSunPSBlobSPIRV, RS64ShadowBlurSunPSBlobSPIRV, "PSMain", shaderFormat));
        rs64ShadowBlurSun.pipelineLayout = blurLayout();
        compDesc.pixelShader = blurSunShader.get();
        compDesc.renderTargetBlend[0].renderTargetWriteMask = uint8_t(RenderColorWriteEnable::ALPHA);
        compDesc.pipelineLayout = rs64ShadowBlurSun.pipelineLayout.get();
        rs64ShadowBlurSun.pipeline = device->createGraphicsPipeline(compDesc);

        // Horizon mirror after the view's late draws: the signed difference as an add (dst + src) and a reverse subtract (dst - src), alpha kept.
        RS64WaterMirrorDescriptorSet mirrorSet;
        auto mirrorLayout = [&]() {
            layoutBuilder.begin();
            layoutBuilder.addDescriptorSet(mirrorSet);
            layoutBuilder.end();
            return layoutBuilder.create(device);
        };
        rs64WaterMirror.pipelineLayout = mirrorLayout();
        rs64WaterMirrorNeg.pipelineLayout = mirrorLayout();
        std::unique_ptr<RenderShader> mirrorShader = device->createShader(CREATE_SHADER_INPUTS(RS64WaterMirrorPSBlobDXIL, RS64WaterMirrorPSBlobSPIRV, RS64WaterMirrorPSBlobSPIRV, "PSMain", shaderFormat));
        std::unique_ptr<RenderShader> mirrorNegShader = device->createShader(CREATE_SHADER_INPUTS(RS64WaterMirrorNegPSBlobDXIL, RS64WaterMirrorNegPSBlobSPIRV, RS64WaterMirrorNegPSBlobSPIRV, "PSMain", shaderFormat));
        compDesc.pixelShader = mirrorShader.get();
        compDesc.renderTargetBlend[0] = add;
        compDesc.pipelineLayout = rs64WaterMirror.pipelineLayout.get();
        rs64WaterMirror.pipeline = device->createGraphicsPipeline(compDesc);
        RenderBlendDesc subtract = add;
        subtract.blendOp = RenderBlendOperation::REV_SUBTRACT;
        compDesc.pixelShader = mirrorNegShader.get();
        compDesc.renderTargetBlend[0] = subtract;
        compDesc.pipelineLayout = rs64WaterMirrorNeg.pipelineLayout.get();
        rs64WaterMirrorNeg.pipeline = device->createGraphicsPipeline(compDesc);
#   endif
    }

    // Shadowed point lights: the light pass with one RayQuery per ranked light, same blends as rs64Lights.
    void RS64TracedLights::build(const RS64TracedInputs &inputs) {
#   ifndef __APPLE__
        RenderDevice *device = inputs.device;
        const RenderShaderFormat shaderFormat = inputs.shaderFormat;
        rs64LightsShadowed.pipelineLayout = inputs.createLayout();
        rs64LightsShadowedDebug.pipelineLayout = inputs.createLayout();
        std::unique_ptr<RenderShader> lightsShadowedShader = device->createShader(CREATE_SHADER_INPUTS(RS64LightsShadowedPSBlobDXIL, RS64LightsShadowedPSBlobSPIRV, RS64LightsShadowedPSBlobSPIRV, "PSMain", shaderFormat));
        RenderGraphicsPipelineDesc pipelineDesc = inputs.createPassDesc();
        pipelineDesc.pixelShader = lightsShadowedShader.get();
        RenderBlendDesc tint = RenderBlendDesc::Copy();
        tint.blendEnabled = true;
        tint.srcBlend = RenderBlend::DEST_COLOR;
        tint.dstBlend = RenderBlend::ONE;
        tint.blendOp = RenderBlendOperation::ADD;
        tint.srcBlendAlpha = RenderBlend::ZERO;
        tint.dstBlendAlpha = RenderBlend::ONE;
        tint.blendOpAlpha = RenderBlendOperation::ADD;
        pipelineDesc.renderTargetBlend[0] = tint;
        pipelineDesc.pipelineLayout = rs64LightsShadowed.pipelineLayout.get();
        rs64LightsShadowed.pipeline = device->createGraphicsPipeline(pipelineDesc);
        RenderGraphicsPipelineDesc shadowedHalfDesc = pipelineDesc;
        shadowedHalfDesc.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
        shadowedHalfDesc.multisampling = RenderMultisampling();
        shadowedHalfDesc.depthTargetFormat = RenderFormat::UNKNOWN;
        shadowedHalfDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        rs64LightsShadowedHalf.pipelineLayout = inputs.createLayout();
        shadowedHalfDesc.pipelineLayout = rs64LightsShadowedHalf.pipelineLayout.get();
        rs64LightsShadowedHalf.pipeline = device->createGraphicsPipeline(shadowedHalfDesc);
        RenderBlendDesc over = RenderBlendDesc::Copy();
        over.blendEnabled = true;
        over.srcBlend = RenderBlend::SRC_ALPHA;
        over.dstBlend = RenderBlend::INV_SRC_ALPHA;
        over.blendOp = RenderBlendOperation::ADD;
        over.srcBlendAlpha = RenderBlend::ZERO;
        over.dstBlendAlpha = RenderBlend::ONE;
        over.blendOpAlpha = RenderBlendOperation::ADD;
        pipelineDesc.renderTargetBlend[0] = over;
        pipelineDesc.pipelineLayout = rs64LightsShadowedDebug.pipelineLayout.get();
        rs64LightsShadowedDebug.pipeline = device->createGraphicsPipeline(pipelineDesc);
#   endif
    }

    void RS64TracedFog::build(const RS64TracedInputs &inputs) {
#   ifndef __APPLE__
        RenderDevice *device = inputs.device;
        const RenderShaderFormat shaderFormat = inputs.shaderFormat;

        // Fog shafts: the fog the sun doesn't reach, subtracted from the game's fog.
        rs64FogShafts.pipelineLayout = inputs.createLayout();
        rs64FogShaftsDebug.pipelineLayout = inputs.createLayout();
        std::unique_ptr<RenderShader> fogShader = device->createShader(CREATE_SHADER_INPUTS(RS64FogShaftsPSBlobDXIL, RS64FogShaftsPSBlobSPIRV, RS64FogShaftsPSBlobSPIRV, "PSMain", shaderFormat));
        RenderGraphicsPipelineDesc pipelineDesc = inputs.createPassDesc();
        pipelineDesc.pixelShader = fogShader.get();
        RenderBlendDesc sub = RenderBlendDesc::Copy();
        sub.blendEnabled = true;
        sub.srcBlend = RenderBlend::ONE;
        sub.dstBlend = RenderBlend::ONE;
        sub.blendOp = RenderBlendOperation::REV_SUBTRACT;
        sub.srcBlendAlpha = RenderBlend::ZERO;
        sub.dstBlendAlpha = RenderBlend::ONE;
        sub.blendOpAlpha = RenderBlendOperation::ADD;
        pipelineDesc.renderTargetBlend[0] = sub;
        pipelineDesc.pipelineLayout = rs64FogShafts.pipelineLayout.get();
        rs64FogShafts.pipeline = device->createGraphicsPipeline(pipelineDesc);

        // Level haze: sunlit air near the camera, traced at half resolution into a float target (march length in alpha), then added (dst + src).
        rs64HazeShafts.pipelineLayout = inputs.createLayout();
        std::unique_ptr<RenderShader> hazeShader = device->createShader(CREATE_SHADER_INPUTS(RS64HazeShaftsPSBlobDXIL, RS64HazeShaftsPSBlobSPIRV, RS64HazeShaftsPSBlobSPIRV, "PSMain", shaderFormat));
        RenderGraphicsPipelineDesc hazeHalfDesc = pipelineDesc;
        hazeHalfDesc.pixelShader = hazeShader.get();
        hazeHalfDesc.renderTargetFormat[0] = RenderFormat::R16G16B16A16_FLOAT;
        hazeHalfDesc.multisampling = RenderMultisampling();
        hazeHalfDesc.depthTargetFormat = RenderFormat::UNKNOWN;
        hazeHalfDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        hazeHalfDesc.pipelineLayout = rs64HazeShafts.pipelineLayout.get();
        rs64HazeShafts.pipeline = device->createGraphicsPipeline(hazeHalfDesc);
        rs64HazeUpsample.pipelineLayout = inputs.createLayout();
        std::unique_ptr<RenderShader> hazeUpShader = device->createShader(CREATE_SHADER_INPUTS(RS64HazeUpsamplePSBlobDXIL, RS64HazeUpsamplePSBlobSPIRV, RS64HazeUpsamplePSBlobSPIRV, "PSMain", shaderFormat));
        RenderBlendDesc hazeAdd = sub;
        hazeAdd.blendOp = RenderBlendOperation::ADD;
        pipelineDesc.pixelShader = hazeUpShader.get();
        pipelineDesc.renderTargetBlend[0] = hazeAdd;
        pipelineDesc.pipelineLayout = rs64HazeUpsample.pipelineLayout.get();
        rs64HazeUpsample.pipeline = device->createGraphicsPipeline(pipelineDesc);
        pipelineDesc.pixelShader = fogShader.get();
        pipelineDesc.renderTargetBlend[0] = RenderBlendDesc::Copy();
        pipelineDesc.pipelineLayout = rs64FogShaftsDebug.pipelineLayout.get();
        rs64FogShaftsDebug.pipeline = device->createGraphicsPipeline(pipelineDesc);
#   endif
    }
};
