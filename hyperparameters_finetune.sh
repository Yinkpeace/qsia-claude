
################################################################################
################################################################################
# NOTE: * Replace ... with the chekcpoint directory.
#       * The dataset_name for this file correspond to 10%/90% (action-label/action-free ratio), 
#       replace dataset_name if using a different dataset capacity.
################################################################################
################################################################################


# GCLAOM
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antmaze-giant-navigate-v0 --train_dataset=antmaze-giant-navigate-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antsoccer-medium-navigate-v0 --train_dataset=antsoccer-medium-navigate-v0-400k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000
python main_finetune.py --env_name=humanoidmaze-medium-navigate-v0 --train_dataset=humanoidmaze-medium-navigate-v0-200k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-large-navigate-v0 --train_dataset=humanoidmaze-large-navigate-v0-200k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-giant-navigate-v0 --train_dataset=humanoidmaze-giant-navigate-v0-400k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=cube-single-play-v0 --train_dataset=cube-single-play-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-double-play-v0 --train_dataset=cube-double-play-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-triple-play-v0 --train_dataset=cube-triple-play-v0-300k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=scene-play-v0 --train_dataset=scene-play-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-3x3-play-v0 --train_dataset=puzzle-3x3-play-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x4-play-v0 --train_dataset=puzzle-4x4-play-v0-100k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x5-play-v0 --train_dataset=puzzle-4x5-play-v0-300k.npz --agent=agents/gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 

# GCLAOM (HIQL-PE)
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antmaze-giant-navigate-v0 --train_dataset=antmaze-giant-navigate-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antsoccer-medium-navigate-v0 --train_dataset=antsoccer-medium-navigate-v0-400k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000
python main_finetune.py --env_name=humanoidmaze-medium-navigate-v0 --train_dataset=humanoidmaze-medium-navigate-v0-200k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100
python main_finetune.py --env_name=humanoidmaze-large-navigate-v0 --train_dataset=humanoidmaze-large-navigate-v0-200k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-giant-navigate-v0 --train_dataset=humanoidmaze-giant-navigate-v0-400k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=cube-single-play-v0 --train_dataset=cube-single-play-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-double-play-v0 --train_dataset=cube-double-play-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-triple-play-v0 --train_dataset=cube-triple-play-v0-300k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=scene-play-v0 --train_dataset=scene-play-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-3x3-play-v0 --train_dataset=puzzle-3x3-play-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=puzzle-4x4-play-v0 --train_dataset=puzzle-4x4-play-v0-100k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=puzzle-4x5-play-v0 --train_dataset=puzzle-4x5-play-v0-300k.npz --agent=agents/hiql_gclaom.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10

# HIQL
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antmaze-giant-navigate-v0 --train_dataset=antmaze-giant-navigate-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antsoccer-medium-navigate-v0 --train_dataset=antsoccer-medium-navigate-v0-400k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=humanoidmaze-medium-navigate-v0 --train_dataset=humanoidmaze-medium-navigate-v0-200k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.actor_subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-large-navigate-v0 --train_dataset=humanoidmaze-large-navigate-v0-200k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.actor_subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-giant-navigate-v0 --train_dataset=humanoidmaze-giant-navigate-v0-400k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.actor_subgoal_steps=100 
python main_finetune.py --env_name=cube-single-play-v0 --train_dataset=cube-single-play-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10 
python main_finetune.py --env_name=cube-double-play-v0 --train_dataset=cube-double-play-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10 
python main_finetune.py --env_name=cube-triple-play-v0 --train_dataset=cube-triple-play-v0-300k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10 
python main_finetune.py --env_name=scene-play-v0 --train_dataset=scene-play-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10 
python main_finetune.py --env_name=puzzle-3x3-play-v0 --train_dataset=puzzle-3x3-play-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x4-play-v0 --train_dataset=puzzle-4x4-play-v0-100k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x5-play-v0 --train_dataset=puzzle-4x5-play-v0-300k.npz --agent=agents/hiql.py --restore_path=... --restore_epoch=900000 --agent.actor_subgoal_steps=10    


# HGCFBC
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antmaze-giant-navigate-v0 --train_dataset=antmaze-giant-navigate-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antsoccer-medium-navigate-v0 --train_dataset=antsoccer-medium-navigate-v0-400k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=humanoidmaze-medium-navigate-v0 --train_dataset=humanoidmaze-medium-navigate-v0-200k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100
python main_finetune.py --env_name=humanoidmaze-large-navigate-v0 --train_dataset=humanoidmaze-large-navigate-v0-200k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-giant-navigate-v0 --train_dataset=humanoidmaze-giant-navigate-v0-400k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=cube-single-play-v0 --train_dataset=cube-single-play-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-double-play-v0 --train_dataset=cube-double-play-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-triple-play-v0 --train_dataset=cube-triple-play-v0-300k.npz --agent=agents/hgcfbc.py --restore_path= --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=scene-play-v0 --train_dataset=scene-play-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=puzzle-3x3-play-v0 --train_dataset=puzzle-3x3-play-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x4-play-v0 --train_dataset=puzzle-4x4-play-v0-100k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x5-play-v0 --train_dataset=puzzle-4x5-play-v0-300k.npz --agent=agents/hgcfbc.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 

# SHARSA
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --offline_steps=5000
python main_finetune.py --env_name=antmaze-giant-navigate-v0 --train_dataset=antmaze-giant-navigate-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --offline_steps=5000
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antsoccer-medium-navigate-v0 --train_dataset=antsoccer-medium-navigate-v0-400k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --offline_steps=5000
python main_finetune.py --env_name=humanoidmaze-medium-navigate-v0 --train_dataset=humanoidmaze-medium-navigate-v0-200k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-large-navigate-v0 --train_dataset=humanoidmaze-large-navigate-v0-200k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-giant-navigate-v0 --train_dataset=humanoidmaze-giant-navigate-v0-400k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=cube-single-play-v0 --train_dataset=cube-single-play-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-double-play-v0 --train_dataset=cube-double-play-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=cube-triple-play-v0 --train_dataset=cube-triple-play-v0-300k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=scene-play-v0 --train_dataset=scene-play-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-3x3-play-v0 --train_dataset=puzzle-3x3-play-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x4-play-v0 --train_dataset=puzzle-4x4-play-v0-100k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-4x5-play-v0 --train_dataset=puzzle-4x5-play-v0-300k.npz --agent=agents/sharsa.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10    

# QSIA
python main_finetune.py --env_name=antmaze-large-navigate-v0 --train_dataset=antmaze-large-navigate-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antmaze-giant-navigate-v0 --train_dataset=antmaze-giant-navigate-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 
python main_finetune.py --env_name=antsoccer-medium-navigate-v0 --train_dataset=antsoccer-medium-navigate-v0-400k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000
python main_finetune.py --env_name=humanoidmaze-medium-navigate-v0 --train_dataset=humanoidmaze-medium-navigate-v0-200k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100
python main_finetune.py --env_name=humanoidmaze-large-navigate-v0 --train_dataset=humanoidmaze-large-navigate-v0-200k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=humanoidmaze-giant-navigate-v0 --train_dataset=humanoidmaze-giant-navigate-v0-400k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.discount=0.995 --agent.subgoal_steps=100 
python main_finetune.py --env_name=cube-single-play-v0 --train_dataset=cube-single-play-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=cube-double-play-v0 --train_dataset=cube-double-play-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=cube-triple-play-v0 --train_dataset=cube-triple-play-v0-300k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=scene-play-v0 --train_dataset=scene-play-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10 
python main_finetune.py --env_name=puzzle-3x3-play-v0 --train_dataset=puzzle-3x3-play-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=puzzle-4x4-play-v0 --train_dataset=puzzle-4x4-play-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
python main_finetune.py --env_name=puzzle-4x5-play-v0 --train_dataset=puzzle-4x5-play-v0-300k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 --agent.subgoal_steps=10
