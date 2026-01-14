"""
STEP 3: FLOOR PLAN DETECTOR - GRADIO APP
==========================================
Web interface to detect: "Is this a floor plan?"

Upload any image and get:
- YES/NO prediction
- Confidence score
- Visual explanation

Run: python step3_deploy_app.py
Then open: http://127.0.0.1:7860
"""

import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import gradio as gr

# ==========================================
# CONFIGURATION
# ==========================================
print("\n" + "="*70)
print("🌐 FLOOR PLAN DETECTOR - DEPLOYMENT")
print("="*70)

MODEL_PATH = 'floorplan_detector.pth'
IMAGE_SIZE = 224
DEVICE = torch.device('cpu')

print(f"\n📋 Configuration:")
print(f"   Model: {MODEL_PATH}")
print(f"   Device: {DEVICE}")
print(f"   Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
print("="*70 + "\n")

# ==========================================
# MODEL DEFINITION
# ==========================================
class FloorPlanDetector(nn.Module):
    """Binary floor plan classifier"""
    
    def __init__(self):
        super(FloorPlanDetector, self).__init__()
        self.model = models.resnet18(pretrained=False)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.model(x)
        x = self.sigmoid(x)
        return x

# ==========================================
# LOAD MODEL
# ==========================================
print("📥 Loading trained model...")

model = FloorPlanDetector().to(DEVICE)

if os.path.exists(MODEL_PATH):
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print(f"✅ Model loaded successfully!")
        print(f"   Best Accuracy: {checkpoint.get('best_val_acc', 'N/A'):.2f}%")
        print(f"   Trained Epochs: {checkpoint.get('epoch', 'N/A')}")
        
    except Exception as e:
        print(f"⚠️ Warning: Could not load model: {e}")
        print("   The app will run but predictions won't work.")
else:
    print(f"\n❌ Model not found: {MODEL_PATH}")
    print("💡 Please run 'python step2_train_model.py' first!\n")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# PREDICTION FUNCTION
# ==========================================
def predict_floorplan(image):
    """
    Predict if image is a floor plan
    
    Args:
        image: PIL Image or numpy array
        
    Returns:
        tuple: (result_text, confidence_chart, annotated_image)
    """
    try:
        # Convert to PIL if numpy
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Ensure RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Store original for annotation
        original_image = image.copy()
        
        # Preprocess
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            output = model(img_tensor)
            confidence = output.item()  # Probability [0, 1]
        
        # Determine prediction
        is_floorplan = confidence > 0.5
        confidence_percent = confidence * 100 if is_floorplan else (1 - confidence) * 100
        
        # Create result text
        if is_floorplan:
            result_emoji = "✅"
            result_text = "YES, THIS IS A FLOOR PLAN"
            result_color = "#10b981"  # Green
            explanation = """
**Why this is classified as a floor plan:**
- Detected architectural layout patterns
- Geometric structures and straight lines
- Top-down view characteristics
- Technical drawing style elements
"""
        else:
            result_emoji = "❌"
            result_text = "NO, THIS IS NOT A FLOOR PLAN"
            result_color = "#ef4444"  # Red
            explanation = """
**Why this is NOT a floor plan:**
- Lacks architectural drawing characteristics
- Natural/photographic appearance
- No clear room layout structure
- Different visual style from floor plans
"""
        
        # Create formatted output
        output_text = f"""
# {result_emoji} {result_text}

## Confidence: {confidence_percent:.1f}%

{explanation}

---

### 📊 Detailed Scores:
- **Floor Plan Probability:** {confidence * 100:.2f}%
- **Not Floor Plan Probability:** {(1 - confidence) * 100:.2f}%

### 🔍 Model Certainty:
"""
        
        # Add certainty level
        if confidence_percent >= 90:
            output_text += "**Very High** - Model is very confident in this prediction"
        elif confidence_percent >= 75:
            output_text += "**High** - Model is confident in this prediction"
        elif confidence_percent >= 60:
            output_text += "**Moderate** - Model is somewhat confident"
        else:
            output_text += "**Low** - Model is uncertain, close to decision boundary"
        
        # Create confidence chart data
        confidence_data = {
            "Floor Plan": confidence,
            "Not Floor Plan": 1 - confidence
        }
        
        # Annotate original image
        annotated_image = original_image.copy()
        draw = ImageDraw.Draw(annotated_image)
        
        # Add prediction box
        width, height = annotated_image.size
        box_height = 80
        
        # Draw semi-transparent box
        overlay = Image.new('RGBA', annotated_image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        
        if is_floorplan:
            box_color = (16, 185, 129, 200)  # Green with transparency
        else:
            box_color = (239, 68, 68, 200)   # Red with transparency
        
        overlay_draw.rectangle(
            [(0, 0), (width, box_height)],
            fill=box_color
        )
        
        # Composite
        annotated_image = Image.alpha_composite(
            annotated_image.convert('RGBA'),
            overlay
        ).convert('RGB')
        
        # Add text
        draw = ImageDraw.Draw(annotated_image)
        
        # Try to use a nice font
        try:
            font_large = ImageFont.truetype("arial.ttf", 28)
            font_small = ImageFont.truetype("arial.ttf", 18)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Draw text
        text_y = 15
        draw.text((15, text_y), f"{result_emoji} {result_text}", 
                 fill='white', font=font_large)
        draw.text((15, text_y + 35), f"Confidence: {confidence_percent:.1f}%", 
                 fill='white', font=font_small)
        
        return output_text, confidence_data, annotated_image
        
    except Exception as e:
        error_msg = f"""
# ❌ ERROR

Could not process image: {str(e)}

Please try:
- Uploading a different image
- Checking if the image file is valid
- Using JPG or PNG format
"""
        return error_msg, {}, None

# ==========================================
# GRADIO INTERFACE
# ==========================================
print("\n🎨 Creating Gradio interface...\n")

# Custom CSS
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
#title {
    text-align: center;
    color: #1e40af;
    font-size: 2.8em;
    font-weight: bold;
    margin-bottom: 5px;
}
#subtitle {
    text-align: center;
    font-size: 1.2em;
    color: #64748b;
    margin-bottom: 30px;
}
"""

# Create interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("<h1 id='title'>🏗️ Floor Plan Detector</h1>")
    gr.Markdown(
        "<p id='subtitle'>Upload any image to detect if it's an architectural floor plan</p>"
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            # Input section
            gr.Markdown("### 📤 Upload Image")
            image_input = gr.Image(
                label="Drop image here or click to upload",
                type="pil",
                height=400
            )
            
            with gr.Row():
                predict_btn = gr.Button(
                    "🔍 Analyze Image", 
                    variant="primary", 
                    size="lg"
                )
                clear_btn = gr.ClearButton(
                    components=[image_input],
                    value="🗑️ Clear",
                    size="lg"
                )
        
        with gr.Column(scale=1):
            # Output section
            gr.Markdown("### 📊 Results")
            
            result_text = gr.Markdown(
                label="Prediction Result",
                value="*Upload an image to see results*"
            )
            
            confidence_chart = gr.Label(
                label="Confidence Scores",
                num_top_classes=2
            )
    
    # Annotated image output
    with gr.Row():
        annotated_output = gr.Image(
            label="Annotated Result",
            type="pil"
        )
    
    
    # Event handlers
    predict_btn.click(
        fn=predict_floorplan,
        inputs=image_input,
        outputs=[result_text, confidence_chart, annotated_output]
    )
    
    image_input.change(
        fn=predict_floorplan,
        inputs=image_input,
        outputs=[result_text, confidence_chart, annotated_output]
    )

# ==========================================
# LAUNCH APP
# ==========================================
if __name__ == '__main__':
    print("="*70)
    print("🚀 LAUNCHING GRADIO APP")
    print("="*70)
    print("\n📱 The app will open in your browser automatically")
    print("   Local URL: http://127.0.0.1:5000")
    print("\n💡 To share publicly, set share=True in demo.launch()")
    print("\n⌨️  Press Ctrl+C to stop the server")
    print("="*70 + "\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=5000,
        share=True,  # Set to True for public link
        show_error=True
    )