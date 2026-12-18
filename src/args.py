import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Inference script for video frame selection and object detection.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--dataroot", type=str, default=None, help="Path to the dataset root directory.")
    parser.add_argument("--version", type=str, default=None, help="Version of the dataset to use.")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to process.")
    parser.add_argument("--yolo_size", type=str, default=None, help="Size of the YOLO model to use (e.g., 'n', 's', 'm', 'l', 'x').")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save output results.")
    parser.add_argument("--flow_threshold", type=float, default=None, help="Threshold for optical flow magnitude.")
    parser.add_argument("--chroma_path", type=str, default=None)
    parser.add_argument("--collection", type=str, default=None, help="Name of the ChromaDB collection.")
    parser.add_argument("--clip_model", type=str, default=None, help="CLIP model to use for embeddings.")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for processing frames.")
    parser.add_argument("--n_results", type=int, default=None)
    parser.add_argument("--return_clips", action="store_true", default=None, help="Export video clips for each result")
    parser.add_argument("--query", type=str, default=None, help="Search query")

    args, _ = parser.parse_known_args()

    return args


if __name__ == "__main__":
    args = parse_args()
    print("Arguments parsed successfully:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")