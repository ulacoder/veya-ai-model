# Veya AI offline demo (no internet)

For competitions where Wi-Fi is not guaranteed (Infomatrix-Asia rule 8.5) and for clinics without a connection.
The whole model (3 full-image networks + optic-disc model) runs on the laptop's CPU, about 2–3 s per image.

## Once, with internet
1. Install Python 3.11–3.13 from python.org (tick "Add python.exe to PATH").
2. `git clone https://github.com/ulacoder/veya-ai-model.git` (or `git pull` in an existing clone).
3. Double-click `tools\run_local.bat`. The first run creates `.venv`, installs packages and joins the ViT weights.

## Every time (works offline)
1. Double-click `tools\run_local.bat`. Wait until the window shows `Application startup complete` (~30 s).
2. `tools\local_demo.html` opens in the browser. Drag a fundus photo onto it.
3. You see the verdict for each disease, the opinion of every network, the Grad-CAM heatmap and the recommendation.

Close the black window to stop the AI. Nothing leaves the laptop: the page sends the photo only to `http://127.0.0.1:8000`.

## Fallback for the web platform
If the cloud server is down, the platform (veya-ai-screening.vercel.app) sends the photo to this local AI by itself.
Keep the black window running and the platform page already open. The first time Chrome or Edge asks for access to
devices on the local network: press "Allow". Check this once before a demo, on the same laptop and browser.
