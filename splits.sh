# 90% action-free / 10% actions
python split_dataset.py -n antmaze-large-navigate-v0.npz -p 10
python split_dataset.py -n antmaze-giant-navigate-v0.npz -p 10 -l 2000

python split_dataset.py -n humanoidmaze-medium-navigate-v0.npz -p 10 -l 2000
python split_dataset.py -n humanoidmaze-large-navigate-v0.npz -p 10 -l 2000
python split_dataset.py -n humanoidmaze-giant-navigate-v0.npz -p 10 -l 4000

python split_dataset.py -n antsoccer-arena-navigate-v0.npz -p 10
python split_dataset.py -n antsoccer-medium-navigate-v0.npz -p 10

python split_dataset.py -n cube-single-play-v0.npz -p 10
python split_dataset.py -n cube-double-play-v0.npz -p 10
python split_dataset.py -n cube-triple-play-v0.npz -p 10

python split_dataset.py -n scene-play-v0.npz -p 10

python split_dataset.py -n puzzle-3x3-play-v0.npz -p 10
python split_dataset.py -n puzzle-4x4-play-v0.npz -p 10
python split_dataset.py -n puzzle-4x5-play-v0.npz -p 10


# 95% action-free / 5% actions
python split_dataset.py -n antmaze-large-navigate-v0.npz -p 5
python split_dataset.py -n antmaze-giant-navigate-v0.npz -p 5 -l 2000

python split_dataset.py -n humanoidmaze-medium-navigate-v0.npz -p 5 -l 2000
python split_dataset.py -n humanoidmaze-large-navigate-v0.npz -p 5 -l 2000
python split_dataset.py -n humanoidmaze-giant-navigate-v0.npz -p 5 -l 4000

python split_dataset.py -n antsoccer-arena-navigate-v0.npz -p 5
python split_dataset.py -n antsoccer-medium-navigate-v0.npz -p 5

python split_dataset.py -n cube-single-play-v0.npz -p 5
python split_dataset.py -n cube-double-play-v0.npz -p 5
python split_dataset.py -n cube-triple-play-v0.npz -p 5

python split_dataset.py -n scene-play-v0.npz -p 5

python split_dataset.py -n puzzle-3x3-play-v0.npz -p 5
python split_dataset.py -n puzzle-4x4-play-v0.npz -p 5
python split_dataset.py -n puzzle-4x5-play-v0.npz -p 5

# 98% action-free / 2% actions
python split_dataset.py -n antmaze-large-navigate-v0.npz -p 2
python split_dataset.py -n antmaze-giant-navigate-v0.npz -p 2 -l 2000

python split_dataset.py -n humanoidmaze-medium-navigate-v0.npz -p 2 -l 2000
python split_dataset.py -n humanoidmaze-large-navigate-v0.npz -p 2 -l 2000
python split_dataset.py -n humanoidmaze-giant-navigate-v0.npz -p 2 -l 4000

python split_dataset.py -n antsoccer-arena-navigate-v0.npz -p 2
python split_dataset.py -n antsoccer-medium-navigate-v0.npz -p 2

python split_dataset.py -n cube-single-play-v0.npz -p 2
python split_dataset.py -n cube-double-play-v0.npz -p 2
python split_dataset.py -n cube-triple-play-v0.npz -p 2

python split_dataset.py -n scene-play-v0.npz -p 2

python split_dataset.py -n puzzle-3x3-play-v0.npz -p 2
python split_dataset.py -n puzzle-4x4-play-v0.npz -p 2
python split_dataset.py -n puzzle-4x5-play-v0.npz -p 2
