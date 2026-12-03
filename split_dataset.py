import numpy as np
import argparse
import os 
import ogbench


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", "-n", type=str, required=True)
    parser.add_argument("--split_size", "-s", default=900000, type=int)
    parser.add_argument("--percentage", "-p", default=10, type=int)
    parser.add_argument("--length", "-l", default=1000, type=int)
    parser.add_argument("--dataset_dir", "-d", type=str, default="~/.ogbench/data/")
    args = parser.parse_args()

    ogbench.download_datasets([args.dataset_name.replace(".npz", "")], args.dataset_dir)

    directory = os.path.expanduser(args.dataset_dir)
    data = np.load(os.path.join(directory, args.dataset_name), mmap_mode='r')
    total_size = data["observations"].shape[0]

    assert 0 < args.percentage < 100, "Percentage parameter should be a number between 0 and 100"

    action_data_size = (args.percentage / 100) * total_size
    if args.percentage < 10:
        action_free_data_size = ((100 - args.percentage) / 100) * total_size
    else:
        action_free_data_size = ((100 - args.percentage) / 100) * total_size - args.length//10

    (terminal_locs,) = np.nonzero(data['terminals'] > 0)
    terminal_idx = np.where(terminal_locs > action_free_data_size)
    partition_idx = terminal_locs[terminal_idx[0][0]]

    resized_data = {}
    for key in data.files:
        resized_data[key] = np.array(data[key][:partition_idx + 1])
    
    dataname = args.dataset_name.replace(".npz", "")
    new_file_name = f"{dataname}-{int(action_free_data_size / 1000)}k.npz"
    print(f"Saved as: {new_file_name}")
    if not os.path.exists(os.path.join(directory, new_file_name)):
        np.savez_compressed(os.path.join(directory, new_file_name), **resized_data)
    else:
        print(f"{new_file_name} is already in folder")

    resized_data = {}
    for key in data.files:
        resized_data[key] = np.array(data[key][partition_idx + 1:])
    
    new_file_name = f"{dataname}-{int((total_size-action_free_data_size) / 1000)}k.npz"
    print(f"Saved as: {new_file_name}")
    if not os.path.exists(os.path.join(directory, new_file_name)):
        np.savez_compressed(os.path.join(directory, new_file_name), **resized_data)
    else:
        print(f"{new_file_name} is already in folder")
