def main():
    print("Hello from hello-pyannote-audio!")

    import os
    hf_token = os.getenv("HF_TOKEN")

    import torch
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    # Community-1 open-source speaker diarization pipeline
    pipeline = Pipeline.from_pretrained(
        # "pyannote/speaker-diarization-community-1",
        "pyannote/speaker-diarization-3.1",
        token=hf_token)
    
    # send pipeline to GPU (when available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   デバイス: {device}")
    pipeline.to(torch.device(device))

    # path = "/home/daiji/win/Downloads/2026/output.m4a"
    path = "sample.wav"

    # apply pretrained pipeline (with optional progress hook)
    with ProgressHook() as hook:
        output = pipeline(path, hook=hook)  # runs locally

    # print the result
    for turn, speaker in output.speaker_diarization:
        print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")


if __name__ == "__main__":
    main()
