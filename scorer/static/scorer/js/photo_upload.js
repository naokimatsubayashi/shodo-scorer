document.querySelectorAll(".photo-form").forEach(function (form) {
  const button = form.querySelector(".photo-button");
  const input = form.querySelector(".photo-input");
  const initiallyDisabled = button.disabled;

  window.addEventListener("pageshow", function (event) {
    if (!event.persisted) return;
    button.disabled = initiallyDisabled;
    input.value = "";
    const status = document.getElementById("upload-status");
    if (status) status.textContent = "";
  });

  button.addEventListener("click", function () {
    input.click();
  });

  input.addEventListener("change", function () {
    if (!input.files.length) return;

    document.querySelectorAll(".photo-button").forEach(function (photoButton) {
      photoButton.disabled = true;
    });
    const status = document.getElementById("upload-status");
    if (status) status.textContent = "写真を読み込んでいます…";
    form.submit();
  });
});
