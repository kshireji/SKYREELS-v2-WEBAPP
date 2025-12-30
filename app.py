import gradio as gr
import os
import random
import time
import torch
from diffusers.utils import load_image
import imageio
from typing import Optional
from PIL import Image
import sys

#导入官方模块
try:
    from skyreels_v2_infer import DiffusionForcingPipeline
    from skyreels_v2_infer.pipelines.image2video_pipeline import resizecrop
    # from skyreels_v2_infer.pipelines import PromptEnhancer # 暂时注释掉，避免联网报错
except ImportError:
    print("Error: 无法导入 skyreels_v2_infer。请确保环境安装正确。")
    sys.exit(1)

#常量设置
DEFAULT_MODEL_ID = "./ckpt/SkyReels-V2-DF-1.3B-540P" 
DEFAULT_RESOLUTION = "540P"

print("----------------------------------------------------------------")
print(f"正在启动服务，开始加载模型: {DEFAULT_MODEL_ID}")
print("这将花费几分钟时间，请耐心等待...")
print("----------------------------------------------------------------")

try:
    pipe = DiffusionForcingPipeline(
        DEFAULT_MODEL_ID,
        dit_path=DEFAULT_MODEL_ID,
        device=torch.device("cuda"),
        weight_dtype=torch.bfloat16,
        use_usp=False,
        offload=True
    )
    print("模型加载成功！")
except Exception as e:
    print(f"模型加载失败: {e}")
    sys.exit(1)


# 视频生成
def generate_video(
    prompt: str,
    seed: int,
    image: Optional[str] = None,
    end_image: Optional[str] = None,
    num_inference_steps: int = 30,
    guidance_scale: float = 6.0,
    fps: int = 24,
    num_frames: int = 97,
):
    print(f"收到任务 -> Prompt: {prompt[:30]}... | Steps: {num_inference_steps}")
    
    try:
        # 设置随机种子
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        # 分辨率设置
        if DEFAULT_RESOLUTION == "540P":
            height, width = 544, 960
        else:
            height, width = 720, 1280

        # 负面提示词
        negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

        # 处理图片
        img_tensor = None
        end_img_tensor = None
        
        if image:
            pil_img = load_image(image) 
            img_tensor = resizecrop(pil_img, height, width)
        
        if end_image:
            pil_end = load_image(end_image)
            end_img_tensor = resizecrop(pil_end, height, width)

        print("配置 TeaCache...")
        pipe.transformer.initialize_teacache(
            enable_teacache=True,
            num_steps=num_inference_steps,
            teacache_thresh=0.3,          
            use_ret_steps=True,           
            ckpt_dir=DEFAULT_MODEL_ID
        )


        print("开始推理...")
        with torch.cuda.amp.autocast(dtype=pipe.transformer.dtype), torch.no_grad():
            video_frames = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=img_tensor,
                end_image=end_img_tensor,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                shift=8.0,
            )[0]

        # 保存视频
        if video_frames is not None:
            current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
            # 清理文件名
            safe_prompt = "".join([c for c in prompt[:30] if c.isalnum() or c in (' ', '_')]).strip().replace(" ", "_")
            video_out_file = f"{safe_prompt}_{seed}_{current_time}.mp4"
            
            output_dir = "results"
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, video_out_file)
            
            print(f"正在保存视频到: {output_path}")
            imageio.mimwrite(output_path, video_frames, fps=fps, quality=8, output_params=["-loglevel", "error"])
            return output_path, "生成成功"
        else:
            return None, "视频帧生成为空"

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"发生错误: {e}"

#gradio区域
with gr.Blocks(title="SkyReels V2 生成器") as iface:
    gr.Markdown("#SkyReels V2 视频生成器")
    gr.Markdown("模型为SkyReels-V2-DF-1.3B-540P，官方项目地址：[SkyworkAI/SkyReels-V2](https://github.com/SkyworkAI/SkyReels-V2)")
    gr.Markdown("模型生成视频时间大概5-10分钟，请耐心等待)")

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="提示词 (Prompt)",
                value="A graceful white swan with a curved neck and delicate feathers swimming in a serene lake at dawn, its reflection perfectly mirrored in the still water as mist rises from the surface.",
                lines=5
            )
            with gr.Row():
                seed = gr.Slider(minimum=0, maximum=2147483647, step=1, label="随机种子 (Seed)", value=42)
                num_inference_steps = gr.Slider(minimum=10, maximum=100, step=1, label="步数 (Steps)", value=30)
            
            with gr.Row():
                guidance_scale = gr.Slider(minimum=1.0, maximum=20.0, step=0.1, label="引导系数 (CFG)", value=6.0)
                fps = gr.Slider(minimum=10, maximum=60, step=1, label="帧率 (FPS)", value=24)
            
            with gr.Row():
                image = gr.Image(label="首帧图像 (图生视频)", type="filepath")
                end_image = gr.Image(label="尾帧图像 (可选)", type="filepath")

            generate_button = gr.Button("生成视频", variant="primary")

        with gr.Column(scale=1):
            output_video = gr.Video(label="生成结果")
            output_status = gr.Textbox(label="系统日志")

    generate_button.click(
        fn=generate_video,
        inputs=[prompt, seed, image, end_image, num_inference_steps, guidance_scale, fps],
        outputs=[output_video, output_status],
    )

if __name__ == "__main__":
    iface.launch(server_name='0.0.0.0', server_port=7860)