from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import os
from datetime import datetime
import random
import skimage.measure
import xarray as xr
from surya.utils.log import create_logger

def transform(
        data: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        sl_scale_factors: np.ndarray,
        epsilons: np.ndarray
    ) -> np.ndarray:
    """
    Implements signum log transform. Drop-in replacement for
    `fast_transform` method above.

    Args:
        data: Numpy array of shape C, H, W
        means: Numpy array of shape C. Mean per channel.
        stds: Numpy array of shape C. Standard deviation per channel.
        sl_scale_factors: Numpy array of shape C. Signum-log scale factors.
        epsilons: Numpy array of shape C. Constant to avoid zero division.

    Returns:
        Numpy array of shape C, H, W.
    """
    means = means.reshape(*means.shape, 1, 1)
    stds = stds.reshape(*stds.shape, 1, 1)
    sl_scale_factors = sl_scale_factors.reshape(*sl_scale_factors.shape, 1, 1)
    epsilons = epsilons.reshape(*epsilons.shape, 1, 1)

    data = data * sl_scale_factors
    data = np.sign(data) * np.log1p(np.abs(data))
    data = (data - means) / (stds + epsilons)

    return data
class RandomChannelMaskerTransform:
    def __init__(self,
                 num_channels: int,
                 num_mask_aia_channels: int,
                 phase: str = "train",
                 drop_hmi_probability: float = 0.0):
        """
        Simple channel masker.

        Multiplies the input by a [C,1,1,1] mask that zeroes a random subset
        of channels (typically AIA), and can optionally drop the HMI channel
        with a given probability. Expects input shaped [C, T, H, W].
        """
        self.num_channels = num_channels
        self.num_mask_aia_channels = num_mask_aia_channels
        self.phase = phase
        self.drop_hmi_probability = drop_hmi_probability

    def __call__(self, input_tensor):
        import random, torch
        # input_tensor is [C, T, H, W]
        C = input_tensor.shape[0]
        k = max(0, min(self.num_mask_aia_channels, C))  # clamp
        mask = torch.ones((C, 1, 1, 1), dtype=input_tensor.dtype, device=input_tensor.device)

        if self.phase == "train" and k > 0:
            channels_to_mask = random.sample(range(C), k)
            mask[channels_to_mask] = 0

        if self.phase == "train" and self.drop_hmi_probability > 0:
            if random.random() < self.drop_hmi_probability:
                # If your convention puts HMI last, this will drop it.
                mask[-1] = 0

        return input_tensor * mask


class HelioNetCDFDataset(Dataset):
    """
    PyTorch dataset to load a curated dataset from the NASA Solar Dynamics
    Observatory (SDO) mission stored as NetCDF files, with handling for variable timesteps.

    Internally maintains two databases. The first is `self.index`. This takes the
    form
                                                                        path  present
        timestep
        2011-01-01 00:00:00  /lustre/fs0/scratch/shared/data/2011/01/Arka_2...        1
        2011-01-01 00:12:00  /lustre/fs0/scratch/shared/data/2011/01/Arka_2...        1
        ...                                                                ...      ...
        2012-11-30 23:48:00  /lustre/fs0/scratch/shared/data/2012/11/Arka_2...        1

    The second is `self.valid_indices`. This is simply a list of timesteps -- entries
    in the index of `self.index` -- which define valid samples. A sample is valid
    when all timestamps that can be reached by entris in
    time_delta_input_minutes and time_delta_target_minutes can be reached from it
    are present.
    """
    def __init__(
        self,
        index_path: str,
        time_delta_input_minutes: list[int],
        time_delta_target_minutes: int,
        n_input_timestamps: int,
        rollout_steps: int,
        scalers=None,
        num_mask_aia_channels: int = 0,
        drop_hmi_probability: float = 0.0,
        use_latitude_in_learned_flow=False,
        channels: list[str] | None = None,
        phase="train",
        pooling: int | None = None,
        random_vert_flip: bool = False,
    ):
        # Store args
        self.index_path = index_path
        self.time_delta_input_minutes = time_delta_input_minutes
        self.time_delta_target_minutes = time_delta_target_minutes
        self.n_input_timestamps = n_input_timestamps
        self.rollout_steps = rollout_steps
        self.scalers = scalers
        self.num_mask_aia_channels = num_mask_aia_channels
        self.drop_hmi_probability = drop_hmi_probability
        self.use_latitude_in_learned_flow = use_latitude_in_learned_flow
        self.phase = phase
        self.pooling = pooling if pooling is not None else 1
        self.random_vert_flip = random_vert_flip
    
        # Default channels (AIA + HMI) if None
        if channels is None:
            channels = ["0094","0131","0171","0193","0211","0304","0335","hmi"]
        self.channels = channels
        self.in_channels = len(self.channels)
    
        # Prepare masker (works with your patched RandomChannelMaskerTransform)
        try:
            self.masker = RandomChannelMaskerTransform(
                num_channels=self.in_channels,
                num_mask_aia_channels=self.num_mask_aia_channels,
                phase=self.phase,
                drop_hmi_probability=self.drop_hmi_probability,
            )
        except NameError:
            self.masker = None
    
        # Placeholders filled later
        self.index = None
        self.valid_indices = None
        self.logger = None
        self.rank = 0

        # Create the index
        self.index = pd.read_csv(index_path)
        self.index = self.index[self.index["present"] == 1]
        self.index["timestep"] = pd.to_datetime(self.index["timestep"]).values.astype(
            "datetime64[ns]"
        )
        self.index.set_index("timestep", inplace=True)
        self.index.sort_index(inplace=True)

        # Filter out rows where the sequence is not fully present
        self.valid_indices = self.filter_valid_indices()
        self.adjusted_length = len(self.valid_indices)

    def __len__(self):
        return self.adjusted_length

    def filter_valid_indices(self):
        valid_indices = []
        time_deltas = np.unique(
            self.time_delta_input_minutes + [self.time_delta_target_minutes]
        )
        time_deltas = pd.to_timedelta(time_deltas, unit='m')

        for reference_timestep in self.index.index:
            required_timesteps = reference_timestep + time_deltas

            if all(t in self.index.index for t in required_timesteps):
                valid_indices.append(reference_timestep)

        return valid_indices

    def __getitem__(self, idx: int) -> dict:
        if self.logger is None:
            self.create_logger()
            self.logger.info(f"HelioNetCDFDataset of length {self.__len__()}.")

        exception_counter = 0
        max_exception = 100

        self.logger.info(f"Starting to retrieve index {idx}.")

        while True:
            try:
                sample = self._get_index_data(idx)
            except Exception as e:
                exception_counter += 1
                if exception_counter >= max_exception:
                    raise e

                reference_timestep = self.valid_indices[idx]
                self.logger.warning(
                    f"Failed retrieving index {idx}. Timestamp {reference_timestep}. Attempt {exception_counter}."
                )

                idx = (idx + 1) % self.__len__()
            else:
                self.logger.info(f"Returning index {idx}.")
                return sample

    def create_logger(self):
        os.makedirs("logs/data", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        pid = os.getpid()
        self.logger = create_logger(
            output_dir="logs/data",
            dist_rank=self.rank,
            name=f"{timestamp}_{self.rank:>03}_data_{self.phase}_{pid}",
        )

    def _get_index_data(self, idx: int) -> dict:
        time_deltas = np.array(
            sorted(
                random.sample(
                    self.time_delta_input_minutes[:-1], self.n_input_timestamps - 1
                )
            )
            + [self.time_delta_target_minutes]
        )
        time_deltas = pd.to_timedelta(time_deltas, unit='m')
        reference_timestep = self.valid_indices[idx]
        required_timesteps = reference_timestep + time_deltas

        sequence_data = [
            self.transform_data(
                self.load_nc_data(
                    self.index.loc[timestep, "path"], timestep, self.channels
                )
            )
            for timestep in required_timesteps
        ]

        # Split sequence_data into inputs and target
        inputs = sequence_data[: -self.rollout_steps - 1]
        targets = sequence_data[-self.rollout_steps - 1 :]

        stacked_inputs = np.stack(inputs, axis=1)
        stacked_targets = np.stack(targets, axis=1)

        timestamps_input = required_timesteps[: -self.rollout_steps - 1]
        timestamps_targets = required_timesteps[-self.rollout_steps - 1 :]

        if self.num_mask_aia_channels > 0 or self.drop_hmi_probability:
            # assert 0 < self.num_mask_aia_channels < self.in_channels, \
            #     f'num_mask_aia_channels = {self.num_mask_aia_channels} should lie between 0 and {self.in_channels}'

            stacked_inputs = self.masker(stacked_inputs)

        time_delta_input_float = (
            time_deltas[-self.rollout_steps - 2]
            - time_deltas[: -self.rollout_steps - 1]
        ) / np.timedelta64(1, "h")
        time_delta_input_float = time_delta_input_float.astype(np.float32)

        lead_time_delta_float = (
            time_deltas[-self.rollout_steps - 2]
            - time_deltas[-self.rollout_steps - 1 :]
        ) / np.timedelta64(1, "h")
        lead_time_delta_float = lead_time_delta_float.astype(np.float32)

        # print('LocalRank', int(os.environ["LOCAL_RANK"]),
        #       'GlobalRank', int(os.environ["RANK"]),
        #       'worker', torch.utils.data.get_worker_info().id,
        #       f': Processed Input: {idx} ',time.time()- start_time)

        metadata = {
            "timestamps_input": timestamps_input,
            "timestamps_targets": timestamps_targets,
        }

        if self.random_vert_flip:
            if torch.bernoulli(torch.ones(()) / 2) == 1:
                stacked_inputs = torch.flip(stacked_inputs, dims=-2)
                stacked_targets = torch.flip(stacked_inputs, dims=-2)

        if self.use_latitude_in_learned_flow:
            from sunpy.coordinates.ephemeris import get_earth

            sequence_latitude = [
                get_earth(timestep).lat.value for timestep in required_timesteps
            ]
            input_latitudes = sequence_latitude[: -self.rollout_steps - 1]
            target_latitude = sequence_latitude[-self.rollout_steps - 1 :]

            return {
                "ts": stacked_inputs,
                "time_delta_input": time_delta_input_float,
                "input_latitudes": input_latitudes,
                "forecast": stacked_targets,
                "lead_time_delta": lead_time_delta_float,
                "forecast_latitude": target_latitude,
            }, metadata

        return {
            "ts": stacked_inputs,
            "time_delta_input": time_delta_input_float,
            "forecast": stacked_targets,
            "lead_time_delta": lead_time_delta_float,
        }, metadata

    def load_nc_data(
        self,
        filepath: str,
        timestep: pd.Timestamp,
        channels: list[str]
    ) -> np.ndarray:
        self.logger.info(f"Reading file {filepath}.")
        with xr.open_dataset(
            filepath, engine="h5netcdf"
        ) as ds:
            data = ds[channels].to_array().values
        return data

    def transformation_inputs(self) -> (np.ndarray, np.ndarray, np.ndarray, np.ndarray):
        means = np.array([self.scalers[ch].mean for ch in self.channels])
        stds = np.array([self.scalers[ch].std for ch in self.channels])
        epsilons = np.array([self.scalers[ch].epsilon for ch in self.channels])
        sl_scale_factors = np.array(
            [self.scalers[ch].sl_scale_factor for ch in self.channels]
        )

        return means, stds, epsilons, sl_scale_factors

    def transform_data(self, data: np.ndarray) -> np.ndarray:
        assert data.ndim == 3

        if self.pooling > 1:
            data = skimage.measure.block_reduce(
                data,
                block_size=(1, self.pooling, self.pooling),
                func=np.mean
            )

        means, stds, epsilons, sl_scale_factors = self.transformation_inputs()
        result_np = transform(data, means, stds, sl_scale_factors, epsilons)
        return result_np

    def __len__(self):
        return len(self.valid_indices)

