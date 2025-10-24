#!/usr/bin/env python3
"""
Cineoo Movie Generator Backend
Handles AI integrations for script generation, image creation, and video production
"""

import os
import json
import asyncio
import aiohttp
import torch
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import base64
from io import BytesIO
from PIL import Image
import tempfile
import uuid
from pathlib import Path

# AI Model Imports
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: Google Gemini not available. Install with: pip install google-generativeai")

try:
    from diffusers import FluxPipeline
    FLUX_AVAILABLE = True
except ImportError:
    FLUX_AVAILABLE = False
    print("Warning: FLUX not available. Install with: pip install diffusers")

try:
    from diffusers import LTXConditionPipeline, LTXLatentUpsamplePipeline
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    from diffusers.utils import export_to_video, load_image, load_video
    LTX_AVAILABLE = True
except ImportError:
    LTX_AVAILABLE = False
    print("Warning: LTX Video not available. Install with: pip install diffusers")

try:
    import elevenlabs
    ELEVENLABS_AVAILABLE = True
except ImportError:
    ELEVENLABS_AVAILABLE = False
    print("Warning: ElevenLabs not available. Install with: pip install elevenlabs")

app = Flask(__name__)
CORS(app)

# Global variables for AI models
gemini_client = None
flux_pipe = None
ltx_pipe = None
ltx_upsample_pipe = None

# Initialize AI models
def initialize_models():
    global gemini_client, flux_pipe, ltx_pipe, ltx_upsample_pipe
    
    # Initialize Gemini
    if GEMINI_AVAILABLE:
        try:
            gemini_client = genai.Client()
            print("✅ Gemini AI initialized successfully")
        except Exception as e:
            print(f"❌ Error initializing Gemini: {e}")
    
    # Initialize FLUX for image generation
    if FLUX_AVAILABLE and torch.cuda.is_available():
        try:
            print("🔄 Loading FLUX model...")
            flux_pipe = FluxPipeline.from_pretrained(
                "black-forest-labs/FLUX.1-schnell", 
                torch_dtype=torch.bfloat16
            )
            flux_pipe.enable_model_cpu_offload()
            print("✅ FLUX model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading FLUX: {e}")
    
    # Initialize LTX Video
    if LTX_AVAILABLE and torch.cuda.is_available():
        try:
            print("🔄 Loading LTX Video models...")
            ltx_pipe = LTXConditionPipeline.from_pretrained(
                "Lightricks/LTX-Video-0.9.8-dev", 
                torch_dtype=torch.bfloat16
            )
            ltx_upsample_pipe = LTXLatentUpsamplePipeline.from_pretrained(
                "Lightricks/ltxv-spatial-upscaler-0.9.8", 
                vae=ltx_pipe.vae, 
                torch_dtype=torch.bfloat16
            )
            ltx_pipe.to("cuda")
            ltx_upsample_pipe.to("cuda")
            ltx_pipe.vae.enable_tiling()
            print("✅ LTX Video models loaded successfully")
        except Exception as e:
            print(f"❌ Error loading LTX Video: {e}")

# API Routes
@app.route('/api/generate-script', methods=['POST'])
async def generate_script():
    """Generate movie script using Gemini AI"""
    try:
        data = request.json
        title = data.get('title', '')
        genre = data.get('genre', '')
        style = data.get('style', '')
        description = data.get('description', '')
        
        if not GEMINI_AVAILABLE or not gemini_client:
            return jsonify({
                'error': 'Gemini AI not available',
                'fallback_script': generate_fallback_script(title, genre, style, description)
            }), 200
        
        prompt = f"""Create a detailed movie script for:
        Title: {title}
        Genre: {genre}
        Visual Style: {style}
        Description: {description}
        
        Please create a script with 3-5 scenes, each scene should be detailed with:
        - Scene description
        - Character dialogue
        - Visual elements
        - Action sequences
        
        Format each scene clearly with scene numbers and descriptions.
        Make it engaging and suitable for the {genre} genre with {style} visual style."""
        
        try:
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            script = response.text
        except Exception as e:
            print(f"Gemini API error: {e}")
            script = generate_fallback_script(title, genre, style, description)
        
        return jsonify({
            'script': script,
            'scenes': extract_scenes_from_script(script)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-image', methods=['POST'])
async def generate_image():
    """Generate scene image using FLUX model"""
    try:
        data = request.json
        scene_description = data.get('scene_description', '')
        style = data.get('style', 'Cinematic')
        scene_number = data.get('scene_number', 1)
        
        if not FLUX_AVAILABLE or not flux_pipe:
            return jsonify({
                'error': 'FLUX model not available',
                'fallback_image': generate_fallback_image(scene_description, style)
            }), 200
        
        # Create enhanced prompt for FLUX
        enhanced_prompt = f"{style} style, {scene_description}, high quality, detailed, cinematic lighting, professional photography"
        
        try:
            # Generate image with FLUX
            image = flux_pipe(
                enhanced_prompt,
                guidance_scale=0.0,
                num_inference_steps=4,
                max_sequence_length=256,
                generator=torch.Generator("cuda" if torch.cuda.is_available() else "cpu").manual_seed(scene_number)
            ).images[0]
            
            # Save image to temporary file
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
            image.save(temp_file.name)
            
            # Convert to base64 for frontend
            with open(temp_file.name, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')
            
            os.unlink(temp_file.name)
            
            return jsonify({
                'image_data': image_data,
                'scene_number': scene_number
            })
            
        except Exception as e:
            print(f"FLUX generation error: {e}")
            return jsonify({
                'error': str(e),
                'fallback_image': generate_fallback_image(scene_description, style)
            }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-video', methods=['POST'])
async def generate_video():
    """Generate video using LTX Video model"""
    try:
        data = request.json
        images = data.get('images', [])
        script = data.get('script', '')
        style = data.get('style', 'Cinematic')
        
        if not LTX_AVAILABLE or not ltx_pipe:
            return jsonify({
                'error': 'LTX Video model not available',
                'fallback_video': 'video_generation_not_available.mp4'
            }), 200
        
        try:
            # Use the first image as the condition
            if not images:
                return jsonify({'error': 'No images provided'}), 400
            
            # Load the first image
            first_image_path = images[0]
            image = load_image(first_image_path)
            video = load_video(export_to_video([image]))
            condition1 = LTXVideoCondition(video=video, frame_index=0)
            
            # Create video prompt from script
            video_prompt = f"{style} style movie scene: {script[:200]}..."
            negative_prompt = "worst quality, inconsistent motion, blurry, jittery, distorted"
            
            expected_height, expected_width = 480, 832
            downscale_factor = 2 / 3
            num_frames = 96
            
            # Generate video at smaller resolution
            downscaled_height, downscaled_width = int(expected_height * downscale_factor), int(expected_width * downscale_factor)
            downscaled_height, downscaled_width = round_to_nearest_resolution_acceptable_by_vae(downscaled_height, downscaled_width)
            
            latents = ltx_pipe(
                conditions=[condition1],
                prompt=video_prompt,
                negative_prompt=negative_prompt,
                width=downscaled_width,
                height=downscaled_height,
                num_frames=num_frames,
                num_inference_steps=30,
                generator=torch.Generator().manual_seed(0),
                output_type="latent",
            ).frames
            
            # Upscale the video
            upscaled_height, upscaled_width = downscaled_height * 2, downscaled_width * 2
            upscaled_latents = ltx_upsample_pipe(
                latents=latents,
                output_type="latent"
            ).frames
            
            # Final denoising
            video = ltx_pipe(
                conditions=[condition1],
                prompt=video_prompt,
                negative_prompt=negative_prompt,
                width=upscaled_width,
                height=upscaled_height,
                num_frames=num_frames,
                denoise_strength=0.4,
                num_inference_steps=10,
                latents=upscaled_latents,
                decode_timestep=0.05,
                image_cond_noise_scale=0.025,
                generator=torch.Generator().manual_seed(0),
                output_type="pil",
            ).frames[0]
            
            # Resize to expected resolution
            video = [frame.resize((expected_width, expected_height)) for frame in video]
            
            # Save video
            video_filename = f"generated_video_{uuid.uuid4().hex}.mp4"
            video_path = f"outputs/{video_filename}"
            os.makedirs("outputs", exist_ok=True)
            export_to_video(video, video_path, fps=24)
            
            return jsonify({
                'video_path': video_path,
                'video_filename': video_filename
            })
            
        except Exception as e:
            print(f"LTX Video generation error: {e}")
            return jsonify({
                'error': str(e),
                'fallback_video': 'video_generation_failed.mp4'
            }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-voiceover', methods=['POST'])
async def generate_voiceover():
    """Generate voiceover using ElevenLabs"""
    try:
        data = request.json
        script = data.get('script', '')
        voice_id = data.get('voice_id', 'default')
        
        if not ELEVENLABS_AVAILABLE:
            return jsonify({
                'error': 'ElevenLabs not available',
                'fallback_audio': 'voiceover_not_available.mp3'
            }), 200
        
        try:
            # Generate voiceover
            audio = elevenlabs.generate(
                text=script,
                voice=voice_id,
                model="eleven_multilingual_v2"
            )
            
            # Save audio file
            audio_filename = f"voiceover_{uuid.uuid4().hex}.mp3"
            audio_path = f"outputs/{audio_filename}"
            os.makedirs("outputs", exist_ok=True)
            
            with open(audio_path, 'wb') as f:
                f.write(audio)
            
            return jsonify({
                'audio_path': audio_path,
                'audio_filename': audio_filename
            })
            
        except Exception as e:
            print(f"ElevenLabs generation error: {e}")
            return jsonify({
                'error': str(e),
                'fallback_audio': 'voiceover_generation_failed.mp3'
            }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-poster', methods=['POST'])
async def generate_poster():
    """Generate movie poster using FLUX"""
    try:
        data = request.json
        title = data.get('title', '')
        genre = data.get('genre', '')
        style = data.get('style', 'Cinematic')
        
        if not FLUX_AVAILABLE or not flux_pipe:
            return jsonify({
                'error': 'FLUX model not available',
                'fallback_poster': generate_fallback_poster(title, genre)
            }), 200
        
        poster_prompt = f"{style} style movie poster for '{title}', {genre} genre, cinematic, professional movie poster design, high quality, detailed"
        
        try:
            image = flux_pipe(
                poster_prompt,
                guidance_scale=0.0,
                num_inference_steps=4,
                max_sequence_length=256,
                generator=torch.Generator("cuda" if torch.cuda.is_available() else "cpu").manual_seed(42)
            ).images[0]
            
            # Save poster
            poster_filename = f"poster_{uuid.uuid4().hex}.png"
            poster_path = f"outputs/{poster_filename}"
            os.makedirs("outputs", exist_ok=True)
            image.save(poster_path)
            
            # Convert to base64
            with open(poster_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')
            
            return jsonify({
                'poster_path': poster_path,
                'poster_filename': poster_filename,
                'poster_data': image_data
            })
            
        except Exception as e:
            print(f"Poster generation error: {e}")
            return jsonify({
                'error': str(e),
                'fallback_poster': generate_fallback_poster(title, genre)
            }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<filename>')
def download_file(filename):
    """Download generated files"""
    try:
        file_path = f"outputs/{filename}"
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Helper functions
def generate_fallback_script(title, genre, style, description):
    """Generate a fallback script when AI is not available"""
    return f"""SCENE 1: OPENING
FADE IN: EXT. FUTURISTIC CITY - NIGHT
The neon lights of the city pulse with energy as our protagonist walks through the bustling streets.

NARRATOR
In a world where dreams become reality, the story of "{title}" begins...

SCENE 2: THE DISCOVERY
INT. SECRET LOCATION - CONTINUOUS
Our hero discovers something that will change everything.

HERO
What is this? It's like nothing I've ever seen before.

SCENE 3: THE CONFRONTATION
EXT. DRAMATIC LOCATION - NIGHT
A thrilling confrontation that tests our hero's resolve.

VILLAIN
You don't understand what you're dealing with.

HERO
I understand enough to know you can't have it.

SCENE 4: THE REVELATION
INT. MYSTICAL CHAMBER - NIGHT
The truth is revealed, and our hero must make a choice.

SCENE 5: THE RESOLUTION
EXT. CITY SKYLINE - DAWN
As the sun rises, our hero stands victorious, having saved the day.

FADE OUT.
THE END"""

def extract_scenes_from_script(script):
    """Extract scene information from script"""
    scenes = []
    lines = script.split('\n')
    current_scene = None
    
    for line in lines:
        if line.strip().startswith('SCENE'):
            if current_scene:
                scenes.append(current_scene)
            current_scene = {
                'title': line.strip(),
                'description': '',
                'dialogue': []
            }
        elif current_scene and line.strip():
            if any(char.isupper() for char in line.strip()) and ':' in line:
                current_scene['dialogue'].append(line.strip())
            else:
                current_scene['description'] += line.strip() + ' '
    
    if current_scene:
        scenes.append(current_scene)
    
    return scenes

def generate_fallback_image(scene_description, style):
    """Generate a fallback image when FLUX is not available"""
    # Create a simple colored rectangle as fallback
    colors = {
        'Cinematic': (102, 126, 234),
        'Animated': (255, 107, 107),
        'Realistic': (78, 205, 196),
        'Artistic': (255, 193, 7),
        'Futuristic': (156, 39, 176),
        'Vintage': (139, 69, 19)
    }
    
    color = colors.get(style, (102, 126, 234))
    
    # Create a simple image
    img = Image.new('RGB', (512, 512), color)
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    img.save(temp_file.name)
    
    # Convert to base64
    with open(temp_file.name, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')
    
    os.unlink(temp_file.name)
    return image_data

def generate_fallback_poster(title, genre):
    """Generate a fallback poster when FLUX is not available"""
    # Create a simple poster design
    img = Image.new('RGB', (800, 1200), (20, 20, 40))
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    img.save(temp_file.name)
    
    # Convert to base64
    with open(temp_file.name, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode('utf-8')
    
    os.unlink(temp_file.name)
    return image_data

def round_to_nearest_resolution_acceptable_by_vae(height, width):
    """Helper function for LTX Video resolution handling"""
    if ltx_pipe and hasattr(ltx_pipe, 'vae_spatial_compression_ratio'):
        height = height - (height % ltx_pipe.vae_spatial_compression_ratio)
        width = width - (width % ltx_pipe.vae_spatial_compression_ratio)
    return height, width

# Health check endpoint
@app.route('/api/health')
def health_check():
    """Check the health of the API and AI models"""
    status = {
        'api': 'healthy',
        'gemini': GEMINI_AVAILABLE and gemini_client is not None,
        'flux': FLUX_AVAILABLE and flux_pipe is not None,
        'ltx_video': LTX_AVAILABLE and ltx_pipe is not None,
        'elevenlabs': ELEVENLABS_AVAILABLE,
        'cuda_available': torch.cuda.is_available()
    }
    return jsonify(status)

if __name__ == '__main__':
    print("🚀 Starting Cineoo Movie Generator Backend...")
    print("🔄 Initializing AI models...")
    
    # Create outputs directory
    os.makedirs("outputs", exist_ok=True)
    
    # Initialize AI models
    initialize_models()
    
    print("✅ Backend ready!")
    print("📡 API endpoints available:")
    print("  - POST /api/generate-script")
    print("  - POST /api/generate-image")
    print("  - POST /api/generate-video")
    print("  - POST /api/generate-voiceover")
    print("  - POST /api/generate-poster")
    print("  - GET /api/health")
    print("  - GET /api/download/<filename>")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
