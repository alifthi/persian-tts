"""Keras 3 version of the exported TensorFlow model.

onnx2tf can write a .keras file itself, but that file does not load back (the rebuilt
graph mixes int32/int64). Instead we wrap the converted SavedModel in one Keras layer.
The .keras file is small: it stores the layer config, and the weights stay in the
SavedModel folder next to it ("saved_model/").

    from persian_tts.export.keras_model import load_keras_model
    model = load_keras_model("exports/tf/model.keras")
    audio, n_samples = model([ids, ids_len, scales, sid])   # same inputs as the TFLite model

Needs TensorFlow + Keras 3 (the .venv-tf environment).
"""
import os

import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="persian_tts")
class SavedModelTTS(keras.layers.Layer):
    """Runs the converted SavedModel. saved_model_dir is relative to the .keras file."""

    def __init__(self, saved_model_dir, **kwargs):
        super().__init__(**kwargs)
        self.saved_model_dir = saved_model_dir
        self.fn = tf.saved_model.load(saved_model_dir).signatures["serving_default"]
        # onnx2tf names the outputs output_0, output_1, ...: pick audio and length by rank
        outs = self.fn.structured_outputs
        audio_keys = [k for k, v in outs.items() if v.shape.rank == 3]
        length_keys = [k for k, v in outs.items() if v.shape.rank == 1]
        if len(audio_keys) != 1 or len(length_keys) != 1:
            raise ValueError("expected a SavedModel from the --portable ONNX export (audio + output_lengths)")
        self.audio_key, self.length_key = audio_keys[0], length_keys[0]

    def call(self, input, input_lengths, scales, sid):  # noqa: A002 (Piper names)
        out = self.fn(input=input, input_lengths=input_lengths, scales=scales, sid=sid)
        return out[self.audio_key], out[self.length_key]

    def compute_output_spec(self, input, input_lengths, scales, sid):  # noqa: A002
        outs = self.fn.structured_outputs
        audio, length = outs[self.audio_key], outs[self.length_key]
        return (keras.KerasTensor(audio.shape, audio.dtype.name),
                keras.KerasTensor(length.shape, length.dtype.name))

    def get_config(self):
        return {**super().get_config(), "saved_model_dir": self.saved_model_dir}


def save_keras_model(export_dir, max_len):
    """Write <export_dir>/model.keras around <export_dir>/saved_model. Returns the path."""
    keras_path = os.path.join(export_dir, "model.keras")
    old_cwd = os.getcwd()
    os.chdir(export_dir)  # store the SavedModel path relative to the .keras file
    try:
        ids = keras.Input(batch_shape=(1, max_len), dtype="int64", name="input")
        ids_len = keras.Input(batch_shape=(1,), dtype="int64", name="input_lengths")
        scales = keras.Input(batch_shape=(3,), dtype="float32", name="scales")
        sid = keras.Input(batch_shape=(1,), dtype="int64", name="sid")
        audio, n_samples = SavedModelTTS("saved_model")(ids, ids_len, scales, sid)
        model = keras.Model([ids, ids_len, scales, sid], [audio, n_samples])
        model.save("model.keras")
    finally:
        os.chdir(old_cwd)
    return keras_path


def load_keras_model(keras_path):
    """Load model.keras; the saved_model/ folder must sit next to it.

    Changes the working directory for a moment (not thread-safe). Plain keras.models.load_model
    also works, but only when run from the folder that holds model.keras.
    """
    old_cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(keras_path)))
    try:
        return keras.models.load_model(os.path.basename(keras_path))
    finally:
        os.chdir(old_cwd)
