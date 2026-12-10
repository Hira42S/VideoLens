
from query import search_videos


QUERIES = {
    "a pedestrian crossing the street": "pedestrian",
    "a truck": "truck",
    "a bus": "bus",
    "a bicycle": "bicycle",
    "a traffic cone": "traffic_cone",
}


def get_top_k(query:str, k:int):
    """ returns the top results based on the query """
    return search_videos(query, n_results=k, video=False)
    

def categories_in_frame(path_to_classes, result:dict):
    """ the frame that we detected, we get the categories back """

    return path_to_classes.get(result["image_path"], set()) # returns a set of categories for this image_path


def precision_at_k(path_to_classes, query, target, k):
    # top_k_results 
    top_k = get_top_k(query, k)
    count = 0
    for result in top_k:
        categories = categories_in_frame(path_to_classes, result)
        if target in categories:
            count += 1
    return count / len(top_k)


if __name__ == "__main__":

    from src.dataloader.nuscenes_dataset import NuScenesLoader

    loader = NuScenesLoader(dataroot="/mnt/i/nuScenes-panoptic-v1.0-all", version="v1.0-mini")
    # nusc = NuScenes(version='v1.0-mini', dataroot='/mnt/i/nuScenes-panoptic-v1.0-all', verbose=True)
    path_to_classes = {str(sample.image_path): set(sample.class_counts) for sample in loader.samples}
    # filename_to_token = {sd['filename']: sd['token'] for sd in loader.sample_data}
    results = get_top_k("a bus", 2)
    print(categories_in_frame(path_to_classes, results[0]))
    # get precision:
    # print(precision_at_k(loader, "a bus", "bus", 2))

    for query, target in QUERIES.items():
        for k in [1, 5, 10]:
            p = precision_at_k(path_to_classes, query, target, k)
            print(f"{query:35} P@{k}: {p:.2f}")
    
