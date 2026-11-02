import io
import os

from django.conf import settings
from django.contrib import messages
from django.shortcuts import render, redirect
from django.core.files.storage import default_storage

from .models_ai.taxonomy import DOMAINS


def index(request):
    total_classes = sum(
        len(domain["classes"]) for domain in DOMAINS.values()
    )

    return render(
        request,
        "classifier/index.html",
        {
            "domains": DOMAINS,
            "total_classes": total_classes,
        },
    )


def run_classification_pipeline(image_path, domain):
    # Load the classification engine only when needed.
    from .models_ai.inference_engine import ClassificationEngine

    engine = ClassificationEngine()
    return engine.predict(image_path, domain)


def classify_image(request):
    if request.method == "POST":
        image = request.FILES.get("image")
        domain = request.POST.get("domain")

        if not image:
            messages.error(request, "Please upload an image.")
            return redirect("index")

        if domain not in DOMAINS:
            messages.error(request, "Please select a valid category.")
            return redirect("index")

        image_path = default_storage.save(
            os.path.join("uploads", image.name),
            image,
        )

        full_path = default_storage.path(image_path)

        try:
            result = run_classification_pipeline(full_path, domain)
        except Exception as error:
            messages.error(request, f"Classification failed: {error}")
            return redirect("index")

        return render(
            request,
            "classifier/result.html",
            {
                "result": result,
                "image_url": default_storage.url(image_path),
                "domain": domain,
            },
        )

    return redirect("index")


def cnn_explorer(request):
    total_classes = sum(
        len(domain["classes"]) for domain in DOMAINS.values()
    )

    return render(
        request,
        "classifier/cnn_explorer.html",
        {
            "domains": DOMAINS,
            "total_classes": total_classes,
        },
    )


def about(request):
    total_classes = sum(
        len(domain["classes"]) for domain in DOMAINS.values()
    )

    return render(
        request,
        "classifier/about.html",
        {
            "domains": DOMAINS,
            "total_classes": total_classes,
        },
    )