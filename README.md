# 🎬 Cineoo - AI Movie Generator

A futuristic AI-powered movie generator that creates complete movies from user input using cutting-edge AI models including Gemini, FLUX, LTX Video, and ElevenLabs.

## ✨ Features

- **🎭 Interactive Movie Creation**: Step-by-step form to input movie details
- **🤖 AI Script Generation**: Uses Google Gemini 2.5 Flash for intelligent script writing
- **🎨 Scene Image Generation**: FLUX model for high-quality scene images
- **🎥 Video Generation**: LTX Video model for creating actual movie videos
- **🎵 Audio Integration**: ElevenLabs for voiceover and sound effects
- **🖼️ Poster Generation**: AI-generated movie posters
- **📱 Futuristic UI**: Modern, responsive interface with real-time progress tracking
- **💾 Download & Share**: Export videos and posters locally

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended for best performance)
- 8GB+ RAM
- 10GB+ free disk space

### Installation

1. **Clone or download the project files**
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python run_movie_generator.py
   ```

4. **Open your browser** and go to: `http://localhost:8000`

## 🎯 How to Use

### 1. Create Your Movie
- Enter movie title and description
- Select genre (Action, Comedy, Drama, Horror, Sci-Fi, etc.)
- Choose visual style (Cinematic, Animated, Realistic, etc.)
- Review your selections

### 2. Generate Script
- AI analyzes your input and creates a detailed script
- Review the generated script with multiple scenes
- Regenerate if needed or approve to continue

### 3. Create Scene Images
- Each scene gets a high-quality AI-generated image
- Review and approve each image individually
- Regenerate specific images if needed

### 4. Generate Video
- AI combines images and script to create a video
- Uses LTX Video model for smooth transitions
- Adds intelligent voiceover and sound effects

### 5. Final Output
- Watch your generated movie
- Download the video file
- Generate and download a movie poster
- Share your creation

## 🔧 Technical Details

### AI Models Used

- **Google Gemini 2.5 Flash**: Script generation and content creation
- **FLUX 1.0 Schnell**: High-quality image generation for scenes
- **LTX Video 0.9.8**: Video generation from images and scripts
- **ElevenLabs**: Voice synthesis and audio generation

### Architecture

- **Frontend**: Single HTML file with modern CSS and JavaScript
- **Backend**: Flask API server with AI model integrations
- **GPU Acceleration**: CUDA support for faster processing
- **Fallback Support**: Graceful degradation when AI models aren't available

### API Endpoints

- `POST /api/generate-script` - Generate movie script
- `POST /api/generate-image` - Generate scene images
- `POST /api/generate-video` - Create video from images
- `POST /api/generate-voiceover` - Add audio narration
- `POST /api/generate-poster` - Create movie poster
- `GET /api/health` - Check system status
- `GET /api/download/<filename>` - Download generated files

## 🛠️ Configuration

### Environment Variables

Create a `.env` file for API keys:

```env
# Google Gemini API Key
GOOGLE_API_KEY=your_gemini_api_key

# ElevenLabs API Key
ELEVENLABS_API_KEY=your_elevenlabs_api_key

# Optional: Custom model paths
FLUX_MODEL_PATH=black-forest-labs/FLUX.1-schnell
LTX_MODEL_PATH=Lightricks/LTX-Video-0.9.8-dev
```

### GPU Requirements

- **Minimum**: 8GB VRAM for FLUX image generation
- **Recommended**: 16GB+ VRAM for smooth video generation
- **CPU Fallback**: Available but significantly slower

## 📁 Project Structure

```
cineoo-movie-generator/
├── movie_generator.html          # Main frontend application
├── movie_generator_backend.py    # Flask backend with AI integrations
├── run_movie_generator.py       # Startup script
├── requirements.txt              # Python dependencies
├── README.md                    # This file
└── outputs/                     # Generated files (created automatically)
    ├── videos/                  # Generated video files
    ├── images/                  # Generated image files
    └── posters/                 # Generated poster files
```

## 🎨 Customization

### Adding New Genres
Edit the genre options in `movie_generator.html`:
```javascript
<div class="genre-option" data-genre="YourGenre">Your Genre</div>
```

### Adding New Styles
Add new visual styles in the style selection:
```javascript
<div class="style-option" data-style="YourStyle">
    <h3>Your Style</h3>
    <p>Description of your style</p>
</div>
```

### Modifying AI Prompts
Edit the prompt templates in `movie_generator_backend.py` to customize AI behavior.

## 🐛 Troubleshooting

### Common Issues

1. **"CUDA out of memory"**
   - Reduce image resolution in FLUX settings
   - Use CPU mode for smaller models
   - Close other GPU-intensive applications

2. **"Model not found"**
   - Check internet connection for model downloads
   - Verify model paths in configuration
   - Ensure sufficient disk space

3. **"API key invalid"**
   - Verify API keys in environment variables
   - Check API key permissions and quotas
   - Ensure keys are properly formatted

4. **Slow generation**
   - Use GPU acceleration when available
   - Reduce model complexity for faster processing
   - Check system resources (RAM, disk space)

### Performance Optimization

- **GPU Memory**: Use `pipe.enable_model_cpu_offload()` for large models
- **Batch Processing**: Generate multiple images simultaneously
- **Caching**: Models are cached after first load
- **Parallel Processing**: Multiple scenes can be processed concurrently

## 🔒 Privacy & Security

- All processing happens locally on your machine
- No data is sent to external services (except AI model APIs)
- Generated files are stored locally in the `outputs/` directory
- API keys are only used for AI model access

## 📊 System Requirements

### Minimum Requirements
- Python 3.8+
- 8GB RAM
- 10GB free disk space
- Internet connection for model downloads

### Recommended Requirements
- Python 3.9+
- 16GB+ RAM
- 20GB+ free disk space
- CUDA-compatible GPU with 8GB+ VRAM
- High-speed internet connection

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the API health endpoint: `http://localhost:5000/api/health`
3. Check system logs for detailed error messages
4. Ensure all dependencies are properly installed

## 🎉 Enjoy Creating Movies!

Cineoo makes it easy to create professional-quality movies with AI. Start with simple concepts and let the AI handle the complex details. Your imagination is the only limit!

---

*Built with ❤️ using cutting-edge AI technology*
