# Online TSM MobileNetV2 Jester (air_swipe_tsm.onnx)

Third-party work, shipped with Kiosk Satellite Ground Control under its own licenses.

Streaming directional hand-swipe classifier from [Temporal Shift Module](https://github.com/mit-han-lab/temporal-shift-module) (Lin, Gan and Han, MIT HAN Lab): the `mobilenetv2_jester_online.pth.tar` causal MobileNetV2 checkpoint trained on the [20BN-Jester](https://developer.qualcomm.com/software/ai-datasets/jester) hand gesture dataset. Converted by `tools/export_vision_models.py` to ONNX at 224x224, opset 17, with BatchNorm2d layers folded into their preceding convolutions and 10 causal shift buffers exposed as explicit inputs and outputs. The weights are otherwise unchanged. Ground Control runs it on Vision Match's burst frames to classify directional air swipes for Compass navigation.

**Temporal Shift Module.** The architecture, training code and pretrained online MobileNetV2 checkpoint are released by MIT HAN Lab under the MIT License: <https://github.com/mit-han-lab/temporal-shift-module/blob/master/LICENSE>. Original checkpoint: <https://hanlab18.mit.edu/projects/tsm/models/mobilenetv2_jester_online.pth.tar>.

The model files are provided as is, without warranty of any kind.
