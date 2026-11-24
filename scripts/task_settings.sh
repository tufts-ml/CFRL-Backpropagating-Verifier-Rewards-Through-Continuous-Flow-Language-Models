# Per-task settings of the paper (sourced by the other scripts). TASK is one of countdown, sudoku, kk, game24.
# SIZE selects the model: B = ELF-B (105M, default), L = ELF-L (652M; countdown, sudoku and game24 only).
# It sets the config, the checkpoint folder checkpoints/$SIZE and the output folder (outputs for B, outputs/L for L).
SIZE=${SIZE:-B}
case $SIZE in
  B) CONFIG=configs/$TASK.yml;       OUT_ROOT=outputs ;;
  L) CONFIG=configs/elf_l/$TASK.yml; OUT_ROOT=outputs/L ;;
  *) echo "unknown SIZE $SIZE (use B or L)"; exit 1 ;;
esac
CKPT_DIR=checkpoints/$SIZE
if [ "$SIZE" = L ] && [ "$TASK" = kk ]; then echo "there is no ELF-L release for kk (task SFT already solves it)"; exit 1; fi
case $TASK in
  countdown|game24|kk) STEPS=64; GAMMA=56; WINDOW=8:40 ;;          # deployment sampler gamma56@64, actor window 8..40
  sudoku)              STEPS=32; GAMMA=28; WINDOW=4:20 ;;          # deployment sampler gamma28@32, actor window 4..20
  *) echo "unknown task $TASK"; exit 1 ;;
esac
case $TASK in
  countdown|game24) SVG_ITERS=1500 ;;
  sudoku|kk)        SVG_ITERS=1000 ;;
esac
# critic pre-training data: sampler, number of rollouts, stored steps, epochs
case $TASK in
  countdown) C_STEPS=16; C_GAMMA=4;  C_ROLLOUTS=64000; C_KS=1,2,4,6,8,10,12,14;   C_EPOCHS=12 ;;
  sudoku)    C_STEPS=32; C_GAMMA=28; C_ROLLOUTS=32000; C_KS=1,6,12,18,24;         C_EPOCHS=12 ;;
  kk)        C_STEPS=64; C_GAMMA=56; C_ROLLOUTS=32000; C_KS=1,8,16,24,32,40,48;   C_EPOCHS=10 ;;
  game24)    C_STEPS=64; C_GAMMA=56; C_ROLLOUTS=16000; C_KS=1,8,16,32,48;         C_EPOCHS=6 ;;
esac
