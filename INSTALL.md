# DeepShield Phase 3 UI bundle: install

cd ~/deepshield
git status --short            # should be clean; commit or stash first
tar xzf ~/Downloads/deepshield_ui_bundle.tar.gz --strip-components=1 -C ~/deepshield
# files written: app.py (replaces skeleton), webapp/, tests/test_app.py (replaces skeleton test),
#                tests/test_webapp_logic.py, scripts/apply_finetuned_patch.py

# 1. wire the fine-tuned model as a whole-image detector (backup .bak is made)
~/.venv/bin/python scripts/apply_finetuned_patch.py core/image_detector.py

# 2. verify
make verify

# 3. run (set the admin password first; the generated one prints in the terminal)
DEEPSHIELD_ADMIN_PASSWORD='ChooseAStrongOne1' ./run.sh
