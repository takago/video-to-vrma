# Third-party components

The MIT LICENSE covers only original video-to-vrma code. The source archive does not include InstantHMR source, pretrained weights, RF-DETR weights, or VRM avatar binaries. Docker builds fetch external dependencies; their own notices and restrictions remain applicable. Do not redistribute a built image or a generated web bundle without checking and retaining the relevant dependency notices.

- InstantHMR: https://github.com/Naturalpad-studio/InstantHMR — Apache-2.0 code except upstream SAM-licensed training portions. The Docker build clones the original repository, preserving its notices.
- Weights: https://huggingface.co/momolesang/InstantHMR — SAM License, default medium-commercial. Other named models additionally restrict use to non-commercial purposes. The shared MHR ONNX graph is subject to SAM License; see the upstream model card. https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE .
- RF-DETR: https://github.com/roboflow/rf-detr — consult version-specific license and model terms.
- VRM Animation specification: https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_vrm_animation-1.0 .
- three.js: https://github.com/mrdoob/three.js ; three-vrm: https://github.com/pixiv/three-vrm ; esbuild: https://github.com/evanw/esbuild .
- FFmpeg, PyTorch, ONNX Runtime, OpenCV, NumPy, SciPy, FastAPI, Uvicorn and dependencies retain their respective licenses. No complete transitive dependency license audit has been performed.
- No code copied from VRMInstantHMR.

- Milo: original sample from https://github.com/takago/VRM-Motion-API (`motion_api/ui/milo.vrm`). Docker fetches it from the selected upstream ref unless a local copy is provided. Retain its original metadata and applicable notices; do not assume that the video-to-vrma MIT license changes any asset terms.
