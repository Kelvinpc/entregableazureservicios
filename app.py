from flask import Flask, request, render_template
from azure.cognitiveservices.vision.computervision import ComputerVisionClient
from msrest.authentication import CognitiveServicesCredentials
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
from io import BytesIO
import base64
import os
from dotenv import load_dotenv


load_dotenv()


VISION_KEY = os.getenv("VISION_KEY")
VISION_ENDPOINT = os.getenv("VISION_ENDPOINT")
computervision_client = ComputerVisionClient(
    VISION_ENDPOINT, CognitiveServicesCredentials(VISION_KEY)
)


LANGUAGE_KEY = os.getenv("LANGUAGE_KEY")
LANGUAGE_ENDPOINT = os.getenv("LANGUAGE_ENDPOINT")
text_client = TextAnalyticsClient(
    endpoint=LANGUAGE_ENDPOINT, credential=AzureKeyCredential(LANGUAGE_KEY)
)


app = Flask(__name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    result_text = ""
    image_base64 = None

    if request.method == "POST":
        file = request.files.get("file")

        if file and allowed_file(file.filename):
            image_bytes = file.read()
            image_stream = BytesIO(image_bytes)
            image_base64 = base64.b64encode(image_bytes).decode("utf-8")

            try:
                
                description = computervision_client.describe_image_in_stream(
                    image_stream, max_candidates=1, language="es"
                )

                if description.captions:
                    result_text += f"**Descripción:** {description.captions[0].text}\n"

                
                image_stream.seek(0)

                ocr_result = computervision_client.recognize_printed_text_in_stream(
                    image=image_stream, language="es"
                )

                lines = []
                for region in ocr_result.regions:
                    for line in region.lines:
                        lines.append(" ".join([w.text for w in line.words]))

                if lines:
                    result_text += "\n**Texto detectado:**\n" + "\n".join(lines)

            except Exception as e:
                result_text = f"Error al procesar la imagen: {str(e)}"
        else:
            result_text = "El archivo cargado no es una imagen válida."

    return render_template("index.html", result=result_text, image_base64=image_base64)


@app.route("/deteccionemocion", methods=["GET", "POST"])
def deteccionemocion():
    result_text = ""
    if request.method == "POST":
        user_text = request.form.get("user_text", "").strip()
        if user_text:
            try:
                response = text_client.analyze_sentiment(
                    documents=[user_text], language="es"
                )[0]
                result_text = f"Sentimiento principal: {response.sentiment}\n"
                result_text += (
                    f"Confianza: Positivo {response.confidence_scores.positive:.2f}, "
                    f"Neutral {response.confidence_scores.neutral:.2f}, "
                    f"Negativo {response.confidence_scores.negative:.2f}"
                )
            except Exception as e:
                result_text = f"Error al analizar el texto: {str(e)}"
        else:
            result_text = "Por favor ingresa un texto para analizar."

    return render_template("deteccionemocion.html", result=result_text)

if __name__ == "__main__":
    app.run(debug=True)
