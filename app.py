from flask import Flask, render_template, request
import os
import shutil
from similarity_utils import find_similar_images

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    uploaded_image = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            upload_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(upload_path)
            uploaded_image = upload_path

            matches = find_similar_images(upload_path)

            # Copy result images to static/results
            results = []
            for m in matches:
                filename = os.path.basename(m["path"])
                dest = os.path.join(RESULT_FOLDER, filename)
                shutil.copy(m["path"], dest)

                results.append({
                    "image": dest,
                    "score": m["score"]
                })

    return render_template(
        "index.html",
        results=results,
        uploaded_image=uploaded_image
    )

if __name__ == "__main__":
    app.run(debug=True)
