# NetraGuard AI

NetraGuard is a browser-based driver drowsiness monitor. It uses a camera and face landmarks to estimate eye openness; when both eyes remain closed for at least 1.5 seconds, it sounds a repeating alarm. Camera frames are processed locally and are not recorded or transmitted.

## Run locally

Camera access requires HTTPS or localhost. From this directory, start a local static server, for example:

```sh
python3 -m http.server 8000
```

Open `http://localhost:8000` in a modern browser, allow camera access, and select **Start monitoring**. The first start downloads the MediaPipe vision model and requires an internet connection. Keep the browser tab visible and the device audio enabled.

Run the focused drowsiness logic tests with:

```sh
npm test
```

## Safety and privacy

This is an assistive alert, not a certified automotive safety system or a substitute for rest. Eye tracking may be inaccurate because of lighting, eyewear, camera placement, or individual differences. Stop driving safely and take a break whenever you feel tired. Do not interact with the device while driving.
