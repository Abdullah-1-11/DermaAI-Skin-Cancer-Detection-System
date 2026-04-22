// Get file input and preview image element
const photoInput = document.getElementById("photo");
const preview = document.getElementById("preview");


// =============================
// Image Preview Functionality
// =============================
photoInput.addEventListener("change", function () {
    const file = this.files[0];

    if (file) {
        const reader = new FileReader();

        reader.onload = function (e) {
            preview.src = e.target.result; // image set
            preview.style.display = "block"; // show image
        };

        reader.readAsDataURL(file);
    }
});


// =============================
// Prediction Function (API Call)
// =============================
async function predict() {
    const fileinput = document.getElementById("photo");
    if (!fileinput.files[0]) {
        document.getElementById("output").innerHTML = "Please upload image";
        return;
    }
    const file = fileinput.files[0];

    let formdata = new FormData();
    formdata.append("file", file);

    const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "post",
        body: formdata
    });

    const data = await response.json();
    document.getElementById("output").innerHTML = data.Prediction;
    document.getElementById("confidence").innerHTML = data.Confidence + "%";

    const gradcamImg = document.getElementById("gradcam");

    if (data.GradCAM) {
        gradcamImg.src = "data:image/jpeg;base64," + data.GradCAM;
        gradcamImg.style.display = "block";
    }
    document.querySelector(".container").classList.add("active");
    document.getElementById("showbutton").style.display = "block";
}


// =============================
// CSV Download Function
// =============================
async function download() {
    const response = await fetch("http://127.0.0.1:8000/csv_download");

    if (!response.ok) {
        document.getElementById("output").innerHTML = "No prediction yet!";
        return;
    }

    const blob = await response.blob();

    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");

    a.href = url;
    a.download = "prediction.csv";
    document.body.appendChild(a);
    a.click();

    a.remove();
}
