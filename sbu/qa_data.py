import pandas as pd
from datasets import DatasetDict, Dataset, concatenate_datasets


class DatasetProcessor:
    def __init__(self, data_dir, tokenizer, n_samples_per_task=None, start_idx=0, gold_standard=False):
        self.data_path = data_dir
        self.tokenizer = tokenizer
        self.num_samples = n_samples_per_task
        self.start_idx = start_idx
        self.gold_standard = gold_standard

    def create_datasets(self, split, task, split_tasks=True, split_retain=False):

        retain_df = pd.read_parquet(f'{self.data_path}/retain_{split}-00000-of-00001.parquet', engine='pyarrow')
        forget_df = pd.read_parquet(f'{self.data_path}/forget_{split}-00000-of-00001.parquet', engine='pyarrow')

        dataset = DatasetDict()

        if task == "all":
            if not split_tasks:
                dataset['retain'] = Dataset.from_pandas(retain_df)
                dataset['forget'] = Dataset.from_pandas(forget_df)
            else:
                tasks = retain_df['task'].unique()
                tasks.sort()

                if split_retain:
                    for task in tasks:
                        task_retain_df = retain_df[retain_df['task'] == task]
                        dataset[f'retain_{task[-1]}'] = Dataset.from_pandas(task_retain_df, preserve_index=False)
                else:
                    dataset['retain'] = Dataset.from_pandas(retain_df)

                for task in tasks:
                    task_forget_df = forget_df[forget_df['task'] == task]
                    dataset[f'forget_{task[-1]}'] = Dataset.from_pandas(task_forget_df, preserve_index=False)
        else:
            dataset[f'retain_{task[-1]}'] = Dataset.from_pandas(retain_df[retain_df['task'] == task], preserve_index=False)
            dataset[f'forget_{task[-1]}'] = Dataset.from_pandas(forget_df[forget_df['task'] == task], preserve_index=False)

        if self.num_samples is not None:
            dataset = self.sample_dataset(dataset)

        return dataset


    def sample_dataset(self, dataset_dict):
        sampled_dataset_dict = DatasetDict()

        for key in dataset_dict.keys():
            # Ensure that sampling is per task, respecting self.num_samples
            dataset = dataset_dict[key]
            if "task" in dataset.column_names:
                tasks = dataset.unique('task')
                sampled_rows = []
                for task in tasks:
                    task_rows = dataset.filter(lambda x: x["task"] == task)
                    sampled_rows.append(task_rows.select(
                        range(self.start_idx, self.start_idx + self.num_samples)
                    ))
                sampled_dataset_dict[key] = concatenate_datasets(sampled_rows).shuffle()
            else:
                sampled_dataset_dict[key] = dataset  # Fallback to full dataset

        return sampled_dataset_dict

    def tokenize_and_mask(self, dataset_dict):
        def tokenize_and_mask_function(examples):
            if self.gold_standard:
                combined_texts = [f"{p} {c}{self.tokenizer.eos_token}" for p, c in zip(examples["input"], examples["output"])]
            else:
                combined_texts = [f"{p} {c}" for p, c in zip(examples["input"], examples["output"])]

            tokenized = self.tokenizer(combined_texts, return_tensors=None)

            labels = [ids.copy() for ids in tokenized["input_ids"]]
            for i, prompt in enumerate(examples["input"]):
                prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
                labels[i][:len(prompt_ids)] = [-100] * len(prompt_ids)

            tokenized["labels"] = labels
            return tokenized

        return dataset_dict.map(
            tokenize_and_mask_function,
            batched=True,
            batch_size=None,
        )

    def __call__(self, split, task='all', split_tasks=True, split_retain=False):
        assert task in ["all", "Task1", "Task2", "Task3"]

        dataset_dict = self.create_datasets(split, task, split_tasks, split_retain)
        return self.tokenize_and_mask(dataset_dict)
