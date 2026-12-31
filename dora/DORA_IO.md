# YOLOE node: inputs and outputs

* **Frames:** self-describing `camera_frame` messages (`perception_models/dora_io.py`), one dora input per camera. The node runs when the first camera sends and every camera has a frame. A packed `rgb` batch from `dora_rgb_source` also works.
* **Prompts:** the `prompt` input takes an Arrow string array or `{"prompts": [...]}`. The text embeddings run on a background thread with their own CUDA stream (`PromptBank`). The frame loop then swaps to the new set at once.
* **Outputs:** `mask_bits` (used on the robot), `masks` and `soft_maps`. The settings key `outputs` selects them. All are described at the top of `perception_models/dora_yoloe.py`.
