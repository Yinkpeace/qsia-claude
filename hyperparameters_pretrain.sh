
################################################################################
################################################################################
# NOTE: The dataset_name for this file correspond to 10%/90% (action-label/action-free ratio), 
#       replace dataset_name if using a different dataset capacity.
################################################################################
################################################################################

# GCLAOM
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antmaze-giant-navigate-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.discount=0.995 
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antsoccer-medium-navigate-v0-3603k.npz --agent=agents/gclaom.py --agent.pretrain=True
python main_pretrain.py --dataset_name=humanoidmaze-medium-navigate-v0-1800k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100
python main_pretrain.py --dataset_name=humanoidmaze-large-navigate-v0-1800k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=humanoidmaze-giant-navigate-v0-3600k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=cube-single-play-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-triple-play-v0-2702k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=scene-play-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-3x3-play-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x4-play-v0-900k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x5-play-v0-2702k.npz --agent=agents/gclaom.py --agent.pretrain=True --agent.subgoal_steps=10


# GCLAOM (HIQL-PE)
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antmaze-giant-navigate-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.discount=0.995 
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antsoccer-medium-navigate-v0-3603k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True
python main_pretrain.py --dataset_name=humanoidmaze-medium-navigate-v0-1800k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=humanoidmaze-large-navigate-v0-1800k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=humanoidmaze-giant-navigate-v0-3600k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=cube-single-play-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-triple-play-v0-2702k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=scene-play-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=puzzle-3x3-play-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x4-play-v0-900k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x5-play-v0-2702k.npz --agent=agents/hiql_gclaom.py --agent.pretrain=True --agent.subgoal_steps=10

# HIQL
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antmaze-giant-navigate-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.discount=0.995
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True
python main_pretrain.py --dataset_name=antsoccer-medium-navigate-v0-3603k.npz --agent=agents/hiql.py --agent.pretrain=True
python main_pretrain.py --dataset_name=humanoidmaze-medium-navigate-v0-1800k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.discount=0.995 --agent.actor_subgoal_steps=100
python main_pretrain.py --dataset_name=humanoidmaze-large-navigate-v0-1800k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.discount=0.995 --agent.actor_subgoal_steps=100 
python main_pretrain.py --dataset_name=humanoidmaze-giant-navigate-v0-3600k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.discount=0.995 --agent.actor_subgoal_steps=100 
python main_pretrain.py --dataset_name=cube-single-play-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-triple-play-v0-2702k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10
python main_pretrain.py --dataset_name=scene-play-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10 
python main_pretrain.py --dataset_name=puzzle-3x3-play-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x4-play-v0-900k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x5-play-v0-2702k.npz --agent=agents/hiql.py --agent.pretrain=True --agent.actor_subgoal_steps=10


# HGCFBC
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antmaze-giant-navigate-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.discount=0.995
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antsoccer-medium-navigate-v0-3603k.npz --agent=agents/hgcfbc.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=humanoidmaze-medium-navigate-v0-1800k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100
python main_pretrain.py --dataset_name=humanoidmaze-large-navigate-v0-1800k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=humanoidmaze-giant-navigate-v0-3600k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=cube-single-play-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-triple-play-v0-2702k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=scene-play-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=puzzle-3x3-play-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=puzzle-4x4-play-v0-900k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=puzzle-4x5-play-v0-2702k.npz --agent=agents/hgcfbc.py --agent.pretrain=True --agent.subgoal_steps=10 

# SHARSA
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antmaze-giant-navigate-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.discount=0.995
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=antsoccer-medium-navigate-v0-3603k.npz --agent=agents/sharsa.py --agent.pretrain=True 
python main_pretrain.py --dataset_name=humanoidmaze-medium-navigate-v0-1800k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100
python main_pretrain.py --dataset_name=humanoidmaze-large-navigate-v0-1800k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=humanoidmaze-giant-navigate-v0-3600k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 
python main_pretrain.py --dataset_name=cube-single-play-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=cube-triple-play-v0-2702k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=scene-play-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10 
python main_pretrain.py --dataset_name=puzzle-3x3-play-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x4-play-v0-900k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10
python main_pretrain.py --dataset_name=puzzle-4x5-play-v0-2702k.npz --agent=agents/sharsa.py --agent.pretrain=True --agent.subgoal_steps=10 


# QSIA
python main_pretrain.py --dataset_name=antmaze-large-navigate-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.expectile=0.7
python main_pretrain.py --dataset_name=antmaze-giant-navigate-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.discount=0.995 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.expectile=0.7 
python main_pretrain.py --dataset_name=antsoccer-medium-navigate-v0-3603k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.expectile=0.7 
python main_pretrain.py --dataset_name=humanoidmaze-medium-navigate-v0-1800k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 --agent.expectile=0.7
python main_pretrain.py --dataset_name=humanoidmaze-large-navigate-v0-1800k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=humanoidmaze-giant-navigate-v0-3600k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.discount=0.995 --agent.subgoal_steps=100 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=cube-single-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=cube-double-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=cube-triple-play-v0-2702k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=scene-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=puzzle-3x3-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=puzzle-4x4-play-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7 
python main_pretrain.py --dataset_name=puzzle-4x5-play-v0-2702k.npz --agent=agents/qsia.py --agent.pretrain=True --agent.subgoal_steps=10 --agent.expectile=0.7
