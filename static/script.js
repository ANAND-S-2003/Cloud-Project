const form = document.getElementById("uploadForm");
const fileInput = document.getElementById("audioFile");
const dropzone = document.getElementById("dropzone");
const fileMeta = document.getElementById("fileMeta");
const statusMessage = document.getElementById("statusMessage");
const genreValue = document.getElementById("genreValue");
const audioPlayer = document.getElementById("audioPlayer");
const audioLink = document.getElementById("audioLink");
const resultCard = document.getElementById("resultCard");
const submitButton = document.getElementById("submitButton");
const buttonText = document.getElementById("buttonText");

function updateFileMeta(file) {
    if (!file) {
        fileMeta.textContent = "No file selected";
        return;
    }

    const sizeInMb = (file.size / (1024 * 1024)).toFixed(2);
    fileMeta.textContent = `${file.name} | ${sizeInMb} MB`;
}

function resetResult() {
    genreValue.textContent = "No result yet";
    audioPlayer.removeAttribute("src");
    audioPlayer.load();
    audioLink.classList.add("is-hidden");
    audioLink.removeAttribute("href");
    resultCard.classList.remove("is-visible");
}

function showResult(genre, url) {
    genreValue.textContent = genre;
    audioPlayer.src = url;
    audioPlayer.load();
    audioLink.href = url;
    audioLink.classList.remove("is-hidden");
    resultCard.classList.remove("is-visible");
    void resultCard.offsetWidth;
    resultCard.classList.add("is-visible");
}

function showStatus(message) {
    statusMessage.textContent = message;
}

function setLoadingState(isLoading) {
    submitButton.disabled = isLoading;
    submitButton.classList.toggle("is-loading", isLoading);
    buttonText.textContent = isLoading ? "Processing..." : "Analyze Audio";
}

["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.add("is-dragover");
    });
});

["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.remove("is-dragover");
    });
});

dropzone.addEventListener("drop", (event) => {
    const files = event.dataTransfer.files;
    if (files.length > 0) {
        fileInput.files = files;
        updateFileMeta(files[0]);
    }
});

fileInput.addEventListener("change", () => {
    updateFileMeta(fileInput.files[0]);
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const audioFile = fileInput.files[0];
    if (!audioFile) {
        showStatus("Please choose an audio file first.");
        resetResult();
        return;
    }

    const formData = new FormData();
    formData.append("file", audioFile);

    setLoadingState(true);
    showStatus("Uploading audio and running genre classification...");

    try {
        const response = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Upload failed.");
        }

        showStatus("Prediction complete. Your cloud audio preview is ready.");
        showResult(data.genre, data.url);
    } catch (error) {
        showStatus(error.message || "Upload failed. Please try again.");
        resetResult();
        console.error("Upload error:", error);
    } finally {
        setLoadingState(false);
    }
});

resetResult();
