import os
from dotenv import load_dotenv
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential


load_dotenv()

endpoint = os.environ.get("VISION_ENDPOINT")
key = os.environ.get("VISION_KEY")

if not endpoint or not key:
    print("Falta definir VISION_ENDPOINT o VISION_KEY")
    exit()


client = ImageAnalysisClient(endpoint=endpoint, credential=AzureKeyCredential(key))

result = client.analyze_from_url(
    image_url="https://learn.microsoft.com/azure/ai-services/computer-vision/media/quickstarts/presentation.png",
    visual_features=[VisualFeatures.READ]
)

print("\nResultados de OCR:")
if result.read is not None:
    for block in result.read.blocks:
        for line in block.lines:
            print(f" Línea: '{line.text}'")
            for word in line.words:
                print(f"    Palabra: '{word.text}', Confianza: {word.confidence:.4f}")
else:
    print(" No se detectó texto en la imagen.")
