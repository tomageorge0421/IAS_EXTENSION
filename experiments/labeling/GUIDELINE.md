# Annotation guideline: is this API a suitable answer to the request?

Each item has a user REQUEST and one ANSWER: the documentation record of a machine-learning model API (from Torch Hub, TensorFlow Hub or HuggingFace). Judge whether loading this model would be a reasonable way to do what the request asks.

Scores
- **2 = suitable**: the model performs the requested task on the requested kind of input, and nothing in the request rules it out. A general-purpose model for the task counts (e.g. any ImageNet classifier for "classify photos of objects"), even if another model might be better.
- **1 = acceptable**: the model does the right task, but the fit is questionable: it is specialised for a narrower or different sub-domain than the request (e.g. a bird-species classifier for "classify animals"), it would need fine-tuning the request does not mention, or it misses a stated preference (speed, size, language) without making the task impossible.
- **0 = not suitable**: wrong task or wrong input/output type (e.g. segmentation when classification is asked, video model for still images, text-to-speech for speech recognition), or a stated hard requirement is clearly violated.

Rules
- Judge from the description and your own knowledge of the model. The `domain` and `functionality` fields in the record are sometimes wrong; do not rely on them alone.
- Do not guess what the "official" answer was. Many different models can be suitable for one request.
- Do not consider whether the call syntax would run; judge only the choice of model.
- Give one short reason (max 20 words) per item.
