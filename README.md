# FaceSwap Studio

A private, 100% client-side AI face swap web application that runs directly in your browser using **MediaPipe Face Landmarker** and HTML5 Canvas. No images are ever uploaded to a server.

## Features

- **Real-Time Live Webcam Mode**: Swap a source face onto your live webcam feed in real time using MediaPipe `VIDEO` mode, reusable offscreen canvases, and bounding-box color matching.
- **468-Point Face Mesh Warping**: Uses MediaPipe Face Landmarker + Bowyer-Watson Delaunay triangulation for accurate expression and pose alignment.
- **Skin-Tone & Lighting Matching**: Automatically adapts color distribution (mean & standard deviation) from the source face to match the target photo.
- **Soft Feathered Blending**: Adjustable edge feathering, color match strength, and face scale sliders with live updates.
- **Multi-Face Target Support**: Detects up to 5 faces in the target photo and lets you choose which face to swap.
- **Split Compare View**: Interactive before/after slider to inspect the blend.
- **Zero Build Step**: Pure static HTML, CSS, and ES modules — ready for GitHub Pages.

## Deploy on GitHub Pages

1. Push this repository to GitHub.
2. Go to **Settings → Pages** in your GitHub repository.
3. Under **Build and deployment**, select **Deploy from a branch**.
4. Choose your `main` branch and `/ (root)` folder, then click **Save**.
5. Your site will be live at `https://<username>.github.io/<repo-name>/`.
