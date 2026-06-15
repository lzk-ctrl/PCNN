  sudo -E env      PATH=/home/lzk/PCNN/envs/pcnn/bin:/usr/local/cuda-12.1/bin:$PATH      LD_LIBRARY_PATH=/home/lzk/PCNN/envs/pcnn/lib/python3.10/site-packages/torch/lib:/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH   CUDA_HOME=/usr/local/cuda-12.1      CUDA_VISIBLE_DEVICES=1      /usr/local/cuda-12.4/bin/nsys profile        -f true        -o /home/lzk/PCNN/nsys/pcnn_pointpillar_synth_metrics        -t cuda,nvtx,cublas,cudnn,osrt        --sample=none        --cpuctxsw=none        --gpu-metrics-device=1        --gpu-metrics-frequency=10000        --stats=true        python tools/profile_pointpillar_synthetic.py          --device cuda:0          --warmup 3          --steps 20          --num_points 120000          --score_thresh 0.5


  ./tools/scripts/run_pointpillar_gpu0_load.sh \
    --warmup 3 \
    --num_points 120000 \
    --score_thresh 0.5 \
    --log_interval 20


./tools/scripts/run_pointpillar_gpu0_load.sh --num_points 120000 --score_thresh 0.5