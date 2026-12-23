# DeepShield: Demo Script and Viva Answers

## Before the demo (10 min)
- Start: `cd ~/deepshield && ./run.sh` (uses ~/.venv, GPU). Run `nvidia-smi` once to confirm the GPU is visible.
- Pre-test 6 files so you know what the app will say: 1 real phone photo WITH GPS, 1 real photo without GPS,
  1 AI image (Gemini or Midjourney), 1 face-swap image, 1 real short video, 1 AI video.
- Keep an admin and a normal-user login ready. Close other GPU apps.
- Never claim the model is always right. Show the reliability panel instead.

## 5-minute flow
1. (30 s) Problem: fake faces, AI images and video are easy to make; one tool should check all of them and say how far to trust it.
2. (30 s) Login as a user, show role-based access (bcrypt, User/Admin).
3. (60 s) Image scan, real photo with GPS: verdict, confidence, reliability panel, metadata (camera, model, date, GPS map link). Say: metadata is supporting evidence only; missing metadata never means fake.
4. (45 s) AI-generated image: LIKELY AI-GENERATED, confidence, evidence summary.
5. (45 s) Face-swap image: face branch (YuNet crop + ViT+CNN hybrid) gives DEEPFAKE. Explain two branches: face-manipulation and whole-image.
6. (45 s) Video scan: frames sampled, per-frame scores, one aggregated verdict, ffprobe metadata.
7. (30 s) History page and CSV export (formula-injection guard).
8. (45 s) Admin: Model Evaluation page. State the limitation openly: ~0.81 accuracy on the benchmark, ~0.55 on unseen generators.
9. (20 s) Close: honest reporting of limits is a design goal.

## If something fails live
- Verdict looks wrong: "This is the known limitation; here is the measured reliability." Do not argue with the screen.
- Slow first scan: model warm-up. Scan again.
- App crash: restart with ./run.sh; history is kept in SQLite.

## Key numbers (from eval/results, see docs/RESULTS.md)
- Whole-image EfficientNet-B0 (canonical224): val 0.814 acc / 0.892 AUC; benchmark test 0.808 / 0.889; external unseen generators 0.552 / 0.692.
- Face branch (ViT+CNN hybrid, DeepFakeFace): val 0.836 acc / 0.889 AUC, n=360, in-distribution only.
- Weakest generators on external data: Imagen 3 (0.33 recall), Firefly (0.37), Midjourney (0.43). Strongest: GLIDE (0.89).
- Video accuracy: NOT measured. Fusion weights (face 0.60 / image 0.40) are configured defaults, not shown to be tuned.

## Viva questions and honest answers
1. How does it work? Face crops go to a face-manipulation model; the whole image goes to an AI-generated detector; scores are fused (0.60/0.40), and a band 0.46-0.54 gives UNCERTAIN. Metadata is shown as supporting evidence.
2. What accuracy did you get? 0.81 on our benchmark split, but only 0.55 on generators the model never saw. We report both.
3. Why is external accuracy so low? The model learns artifacts of its training generators; newer commercial generators look different. This is a known open problem in the field.
4. What did you do to avoid fake-good numbers? SHA256 splits, external set never used for tuning, thresholds tuned on validation only, and format/geometry probes.
5. What was the 0.964 result? A padding (letterbox) shortcut: geometry alone gave 0.974 AUC and the model scored 0.451 on external data. We excluded it from all reported results.
6. Why did you fine-tune EfficientNet-B0? Pretrained detectors were near chance on our data (0.56-0.58 accuracy); fine-tuning reached 0.81. EfficientNet-B0 is small enough for an 8 GB laptop GPU.
7. How is the face branch limited? One dataset (DeepFakeFace), validation only, n=360; not tested on FaceForensics++ or Celeb-DF.
8. Is metadata proof? No. Platforms strip it. It never decides a fake verdict on its own.
9. How is video handled? Frame sampling, per-frame scoring, aggregation, ffprobe metadata. Video accuracy was not measured quantitatively.
10. How do you protect uploads and users? bcrypt passwords, upload type/size validation, temp upload deleted after the scan, CSV export escapes formulas.
11. What would you improve? Train on newer generators, test on FaceForensics++/Celeb-DF, try CLIP-feature probes, tune fusion weights on validation, add temporal video models.
12. Does it use the GPU? Yes: PyTorch 2.11 + CUDA 12.8, fp16, RTX 5060 8 GB.
