import logging
import os
from abc import ABC, abstractmethod
import time
import csv

import numpy as np
import tensorflow as tf

from util import io_utils, dataset_utils
from util.keras_utils import ConstantThenLinearDecay
from networks import joint_unet_generator, conditional_patchgan_discriminator


class MDIGANModel(ABC):
    def __init__(self, config):
        self.config = config

        self.generator_optimizer = None
        self.discriminator_1_optimizer = None
        self.discriminator_3_optimizer = None

        self.is_four_frame_contract = (
            config.number_of_domains == 4 and
            config.domains == ["frame0", "frame1", "frame2", "frame3"]
        )
        self.is_three_frame_single_input_contract = (
            config.number_of_domains == 3 and
            config.domains == ["frame0", "frame1", "frame2"]
        )
        if not (self.is_four_frame_contract or self.is_three_frame_single_input_contract):
            raise ValueError(
                "Unsupported temporal contract. Expected domains [frame0 frame1 frame2 frame3] "
                "or [frame0 frame1 frame2]."
            )

        if self.is_four_frame_contract:
            # concat(frame0_rgb, frame2_rgb) -> predicts concat(frame1_rgb, frame3_rgb)
            self.source_labels = ("frame0", "frame2")
            self.target_labels = ("frame1", "frame3")
        else:
            # concat(frame1_rgb) -> predicts concat(frame0_rgb, frame2_rgb)
            self.source_labels = ("frame1",)
            self.target_labels = ("frame0", "frame2")

        self.generator_input_channels = 3 * len(self.source_labels)
        self.generator_output_channels = 6
        self.discriminator_input_channels = self.generator_input_channels + 3

        self.generator = joint_unet_generator(
            config.image_size,
            input_channels=self.generator_input_channels,
            output_channels=self.generator_output_channels,
            capacity=config.capacity,
        )

        # D1 judges concat(source_input_rgb, target_a_rgb)
        # D2 judges concat(source_input_rgb, target_b_rgb)
        self.discriminator_1 = conditional_patchgan_discriminator(
            config.image_size, input_channels=self.discriminator_input_channels, name="ConditionalPatchGAN_D1")
        self.discriminator_3 = conditional_patchgan_discriminator(
            config.image_size, input_channels=self.discriminator_input_channels, name="ConditionalPatchGAN_D2")

        # Backward compatibility for existing summary/save code paths.
        self.discriminator = self.discriminator_1
        self.discriminators = [self.discriminator_1, self.discriminator_3]

        self.lambda_l1 = config.lambda_l1
        self.lambda_edge = config.lambda_edge
        self.best_eval_l1 = float("inf")
        self.best_eval_step = -1
        self.best_eval_fid = float("inf")
        self.best_eval_fid_step = -1
        self._inception_model = None
        self.eval_metrics_csv_path = os.path.join(self.config.get_output_folder(), "eval_metrics.csv")
        self._init_eval_metrics_csv()

    def _init_eval_metrics_csv(self):
        io_utils.ensure_folder_structure(self.config.get_output_folder())
        with open(self.eval_metrics_csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "step",
                    "l1_avg",
                    "fid_prev",
                    "fid_next",
                    "fid_all",
                    "fid_prev_x0_01",
                    "fid_next_x0_01",
                    "fid_all_x0_01",
                    "best_l1_so_far",
                    "best_fid_so_far",
                ],
            )
            writer.writeheader()

    def _append_eval_metrics(self, step, metrics):
        with open(self.eval_metrics_csv_path, "a", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "step",
                    "l1_avg",
                    "fid_prev",
                    "fid_next",
                    "fid_all",
                    "fid_prev_x0_01",
                    "fid_next_x0_01",
                    "fid_all_x0_01",
                    "best_l1_so_far",
                    "best_fid_so_far",
                ],
            )
            writer.writerow({
                "step": int(step),
                "l1_avg": f"{metrics['l1_avg']:.6f}",
                "fid_prev": f"{metrics['fid_prev']:.6f}",
                "fid_next": f"{metrics['fid_next']:.6f}",
                "fid_all": f"{metrics['fid_all']:.6f}",
                "fid_prev_x0_01": f"{(metrics['fid_prev'] / 100.0):.6f}",
                "fid_next_x0_01": f"{(metrics['fid_next'] / 100.0):.6f}",
                "fid_all_x0_01": f"{(metrics['fid_all'] / 100.0):.6f}",
                "best_l1_so_far": f"{self.best_eval_l1:.6f}" if np.isfinite(self.best_eval_l1) else "inf",
                "best_fid_so_far": f"{self.best_eval_fid:.6f}" if np.isfinite(self.best_eval_fid) else "inf",
            })

    def _get_inception_model(self):
        if self._inception_model is None:
            self._inception_model = tf.keras.applications.InceptionV3(
                include_top=False, pooling="avg", weights="imagenet"
            )
        return self._inception_model

    def _inception_features(self, image_batch):
        inception_model = self._get_inception_model()
        batch = tf.clip_by_value((image_batch + 1.0) * 127.5, 0.0, 255.0)
        batch = tf.image.resize(batch, [299, 299], method="bilinear")
        batch = tf.keras.applications.inception_v3.preprocess_input(batch)
        features = inception_model(batch, training=False)
        return features.numpy().astype(np.float64)

    def _covariance(self, features):
        cov = np.cov(features, rowvar=False, bias=True)
        if np.ndim(cov) == 0:
            dim = features.shape[1]
            return np.zeros((dim, dim), dtype=np.float64)
        return cov.astype(np.float64)

    def _sqrtm_psd(self, matrix, eps=1e-6):
        matrix = (matrix + matrix.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = np.clip(eigenvalues, a_min=0.0, a_max=None)
        return (eigenvectors * np.sqrt(eigenvalues + eps)) @ eigenvectors.T

    def _compute_fid(self, real_features, fake_features, eps=1e-6):
        mu_real = np.mean(real_features, axis=0)
        mu_fake = np.mean(fake_features, axis=0)
        sigma_real = self._covariance(real_features)
        sigma_fake = self._covariance(fake_features)

        diff = mu_real - mu_fake
        sigma_real = sigma_real + np.eye(sigma_real.shape[0]) * eps
        sigma_fake = sigma_fake + np.eye(sigma_fake.shape[0]) * eps

        sqrt_sigma_real = self._sqrtm_psd(sigma_real, eps)
        middle = sqrt_sigma_real @ sigma_fake @ sqrt_sigma_real
        covmean = self._sqrtm_psd(middle, eps)

        fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
        return float(np.real(fid))

    def _assert_contract_shapes(self, source_frames, target_a, target_b):
        for frame in [*source_frames, target_a, target_b]:
            tf.debugging.assert_rank(frame, 4)
            tf.debugging.assert_equal(tf.shape(frame)[-1], 3,
                                      message="All temporal-contract frames must be RGB tensors with 3 channels")

        source_input = tf.concat(source_frames, axis=-1)
        target_pair = tf.concat([target_a, target_b], axis=-1)
        tf.debugging.assert_equal(tf.shape(source_input)[-1], self.generator_input_channels,
                                  message="Temporal contract generator input channels mismatch")
        tf.debugging.assert_equal(tf.shape(target_pair)[-1], 6,
                                  message="Temporal contract targets must produce 6 channels")
        return source_input, target_pair

    def _split_contract_tensors(self, batch):
        """
        Returns source frames and target frames as RGB tensors.

        4-frame contract expects dataset order: (frame0, frame2, frame1, frame3)
        3-frame contract expects dataset order: (frame1, frame0, frame2)
        """
        if isinstance(batch, (tuple, list)):
            if self.is_four_frame_contract:
                frame0_rgba, frame2_rgba, frame1_rgba, frame3_rgba = batch
                source_frames_rgba = [frame0_rgba, frame2_rgba]
                target_a_rgba, target_b_rgba = frame1_rgba, frame3_rgba
            else:
                frame1_rgba, frame0_rgba, frame2_rgba = batch
                source_frames_rgba = [frame1_rgba]
                target_a_rgba, target_b_rgba = frame0_rgba, frame2_rgba
        else:
            if self.is_four_frame_contract:
                frame0_rgba, frame1_rgba, frame2_rgba, frame3_rgba = tf.unstack(batch, axis=0)
                source_frames_rgba = [frame0_rgba, frame2_rgba]
                target_a_rgba, target_b_rgba = frame1_rgba, frame3_rgba
            else:
                frame0_rgba, frame1_rgba, frame2_rgba = tf.unstack(batch, axis=0)
                source_frames_rgba = [frame1_rgba]
                target_a_rgba, target_b_rgba = frame0_rgba, frame2_rgba

        source_frames = [frame[..., :3] for frame in source_frames_rgba]
        target_a = target_a_rgba[..., :3]
        target_b = target_b_rgba[..., :3]
        return source_frames, target_a, target_b

    def _log_startup_shapes(self, batch):
        source_frames, target_a, target_b = self._split_contract_tensors(batch)
        source_input, target_pair = self._assert_contract_shapes(source_frames, target_a, target_b)

        tf.debugging.assert_equal(tf.shape(source_input)[-1], self.generator_input_channels,
                                  message="Generator temporal input channels mismatch")
        tf.debugging.assert_equal(tf.shape(target_pair)[-1], 6,
                                  message="Generator temporal targets must have 6 channels")

        fake_pair = self.generator(source_input, training=False)
        tf.debugging.assert_equal(tf.shape(fake_pair)[-1], 6,
                                  message="Generator temporal output must have 6 channels")

        d_input = tf.concat([source_input, target_a], axis=-1)
        tf.debugging.assert_equal(tf.shape(d_input)[-1], self.discriminator_input_channels,
                                  message="Conditional discriminator input channels mismatch")

        source_shapes = [f"{label}: {source_frames[i].shape}" for i, label in enumerate(self.source_labels)]
        print("[ShapeCheck]", " ".join(source_shapes),
              f"{self.target_labels[0]}_gt:", target_a.shape,
              f"{self.target_labels[1]}_gt:", target_b.shape)
        print("[ShapeCheck] generator_in:", source_input.shape,
              "target_pair:", target_pair.shape,
              "generator_out:", fake_pair.shape,
              "disc_in:", d_input.shape)

    def fit(self, train_ds, test_ds, steps, evaluate_steps):
        # initialize generator and discriminator optimizers
        lr_generator = ConstantThenLinearDecay(self.config.lr, steps)
        lr_discriminator_1 = ConstantThenLinearDecay(self.config.lr, steps)
        lr_discriminator_3 = ConstantThenLinearDecay(self.config.lr, steps)

        self.generator_optimizer = tf.keras.optimizers.Adam(learning_rate=lr_generator, beta_1=0.5, beta_2=0.999)
        self.discriminator_1_optimizer = tf.keras.optimizers.Adam(learning_rate=lr_discriminator_1,
                                                                  beta_1=0.5, beta_2=0.999)
        self.discriminator_3_optimizer = tf.keras.optimizers.Adam(learning_rate=lr_discriminator_3,
                                                                  beta_1=0.5, beta_2=0.999)

        for startup_batch in train_ds.take(1):
            self._log_startup_shapes(startup_batch)
            break

        examples_for_visualization = self.select_examples_for_visualization(train_ds, test_ds)

        training_start_time = time.time()
        step_start_time = training_start_time

        for step, batch in train_ds.repeat().take(steps).enumerate():
            # every UPDATE_STEPS and in the beginning, visualize x images to see how training is going...
            it_is_time_to_evaluate = (step + 1) % evaluate_steps == 0 or step == steps - 1
            if it_is_time_to_evaluate:
                if step != 0:
                    io_utils.show_eta(training_start_time, step_start_time, step, steps, evaluate_steps)

                step_start_time = time.time()

                save_image_name = os.sep.join([
                    self.config.get_output_folder(),
                    "step_{:06d},update_{:03d}.png".format(step + 1, (step + 1) // evaluate_steps)
                ])
                logging.info(f"Previewing images generated at step {step + 1} (train + test)...")
                io_utils.preview_generated_images_during_training(self, examples_for_visualization,
                                                                  save_image_name, step + 1)

                metrics = self.evaluate_dual_target_metrics(test_ds)
                current_eval_l1 = metrics["l1_avg"]
                current_eval_fid = metrics["fid_all"]

                logging.info(
                    f"Validation metrics | L1(avg): {current_eval_l1:.6f} | "
                    f"FID(prev): {metrics['fid_prev']:.6f} | "
                    f"FID(next): {metrics['fid_next']:.6f} | "
                    f"FID(all): {current_eval_fid:.6f}"
                )

                if current_eval_l1 < self.best_eval_l1:
                    self.best_eval_l1 = current_eval_l1
                    self.best_eval_step = int(step + 1)
                    io_utils.save_generator(self, "best-saved-model")
                    logging.info(
                        f"New best checkpoint at step {self.best_eval_step}: "
                        f"val_l1={self.best_eval_l1:.6f} (saved to best-saved-model)"
                    )

                if current_eval_fid < self.best_eval_fid:
                    self.best_eval_fid = current_eval_fid
                    self.best_eval_fid_step = int(step + 1)
                    logging.info(
                        f"New best FID checkpoint at step {self.best_eval_fid_step}: "
                        f"fid_all={self.best_eval_fid:.6f}"
                    )

                self._append_eval_metrics(step + 1, metrics)

                logging.info(f"Step: {(step + 1) / 1000}k")
                if step < steps - 1:
                    print("_" * (evaluate_steps // 10))

            # actually TRAIN
            self.train_step(batch, step, evaluate_steps)

            # dot feedback for every 10 training steps
            if (step + 1) % 10 == 0 and step < steps - 1:
                print(".", end="", flush=True)

        logging.info("About to exit the training loop...")
        logging.info(
            f"Best validation L1: {self.best_eval_l1:.6f} at step {self.best_eval_step} | "
            f"Best FID(all): {self.best_eval_fid:.6f} at step {self.best_eval_fid_step}"
        )
        logging.info(f"Saved per-eval metrics to {self.eval_metrics_csv_path}")

    def evaluate_dual_target_l1(self, dataset):
        total_l1 = 0.0
        batches = 0

        for batch in dataset:
            source_frames, target_a, target_b = self._split_contract_tensors(batch)
            source_input, _ = self._assert_contract_shapes(source_frames, target_a, target_b)
            fake_pair = self.generator(source_input, training=False)
            pred_target_a = fake_pair[..., :3]
            pred_target_b = fake_pair[..., 3:6]

            l1_a = tf.reduce_mean(tf.abs(pred_target_a - target_a))
            l1_b = tf.reduce_mean(tf.abs(pred_target_b - target_b))
            l1_avg = (l1_a + l1_b) / 2.0

            total_l1 += float(l1_avg.numpy())
            batches += 1

        if batches == 0:
            return float("inf")

        return total_l1 / batches

    def evaluate_dual_target_metrics(self, dataset):
        total_l1 = 0.0
        batches = 0

        real_prev_features = []
        fake_prev_features = []
        real_next_features = []
        fake_next_features = []

        for batch in dataset:
            source_frames, target_a, target_b = self._split_contract_tensors(batch)
            source_input, _ = self._assert_contract_shapes(source_frames, target_a, target_b)
            fake_pair = self.generator(source_input, training=False)
            pred_target_a = fake_pair[..., :3]
            pred_target_b = fake_pair[..., 3:6]

            l1_a = tf.reduce_mean(tf.abs(pred_target_a - target_a))
            l1_b = tf.reduce_mean(tf.abs(pred_target_b - target_b))
            total_l1 += float(((l1_a + l1_b) / 2.0).numpy())
            batches += 1

            real_prev_features.append(self._inception_features(target_a))
            fake_prev_features.append(self._inception_features(pred_target_a))
            real_next_features.append(self._inception_features(target_b))
            fake_next_features.append(self._inception_features(pred_target_b))

        if batches == 0:
            return {
                "l1_avg": float("inf"),
                "fid_prev": float("inf"),
                "fid_next": float("inf"),
                "fid_all": float("inf"),
            }

        real_prev = np.concatenate(real_prev_features, axis=0)
        fake_prev = np.concatenate(fake_prev_features, axis=0)
        real_next = np.concatenate(real_next_features, axis=0)
        fake_next = np.concatenate(fake_next_features, axis=0)

        fid_prev = self._compute_fid(real_prev, fake_prev)
        fid_next = self._compute_fid(real_next, fake_next)
        fid_all = self._compute_fid(
            np.concatenate([real_prev, real_next], axis=0),
            np.concatenate([fake_prev, fake_next], axis=0),
        )

        return {
            "l1_avg": total_l1 / batches,
            "fid_prev": fid_prev,
            "fid_next": fid_next,
            "fid_all": fid_all,
        }

    def _mse_real(self, prediction):
        return tf.reduce_mean(tf.math.squared_difference(prediction, 1.0))

    def _mse_fake(self, prediction):
        return tf.reduce_mean(tf.math.square(prediction))

    def _edge_map(self, image):
        # image shape: [b, s, s, 3]
        # sobel shape: [b, s, s, 3, 2]
        return tf.image.sobel_edges(image)

    def _edge_loss(self, pred, real):
        return tf.reduce_mean(tf.abs(self._edge_map(pred) - self._edge_map(real)))

    @tf.function
    def train_step(self, batch, step, update_steps):
        source_frames, target_a, target_b = self._split_contract_tensors(batch)
        source_input, target_pair = self._assert_contract_shapes(source_frames, target_a, target_b)

        tf.debugging.assert_equal(tf.shape(source_input)[-1], self.generator_input_channels,
                                  message="Generator temporal input channels mismatch")
        tf.debugging.assert_equal(tf.shape(target_pair)[-1], 6,
                                  message="Temporal targets must have 6 channels")

        with tf.GradientTape(persistent=True) as tape:
            # Joint prediction [b, s, s, 6] = [pred_target_a_rgb, pred_target_b_rgb]
            fake_pair = self.generator(source_input, training=True)
            tf.debugging.assert_equal(tf.shape(fake_pair)[-1], 6,
                                      message="Generator temporal output must have 6 channels")
            pred_target_a = fake_pair[..., :3]
            pred_target_b = fake_pair[..., 3:6]

            # Conditional discriminator inputs [b, s, s, source_channels + 3]
            real_d1_input = tf.concat([source_input, target_a], axis=-1)
            fake_d1_input = tf.concat([source_input, pred_target_a], axis=-1)
            real_d3_input = tf.concat([source_input, target_b], axis=-1)
            fake_d3_input = tf.concat([source_input, pred_target_b], axis=-1)
            tf.debugging.assert_equal(tf.shape(real_d1_input)[-1], self.discriminator_input_channels,
                                      message="D1 input channels mismatch")
            tf.debugging.assert_equal(tf.shape(real_d3_input)[-1], self.discriminator_input_channels,
                                      message="D2 input channels mismatch")

            real_d1_pred = self.discriminator_1(real_d1_input, training=True)
            fake_d1_pred = self.discriminator_1(fake_d1_input, training=True)
            real_d3_pred = self.discriminator_3(real_d3_input, training=True)
            fake_d3_pred = self.discriminator_3(fake_d3_input, training=True)

            # Discriminator losses
            d1_loss = self._mse_real(real_d1_pred) + self._mse_fake(fake_d1_pred)
            d3_loss = self._mse_real(real_d3_pred) + self._mse_fake(fake_d3_pred)
            d_total = d1_loss + d3_loss

            # Generator adversarial losses
            g_adv_1 = self._mse_real(fake_d1_pred)
            g_adv_3 = self._mse_real(fake_d3_pred)
            g_adv = g_adv_1 + g_adv_3

            # Reconstruction losses for both missing frames
            g_l1 = tf.reduce_mean(tf.abs(pred_target_a - target_a)) + tf.reduce_mean(tf.abs(pred_target_b - target_b))

            # Edge losses for both missing frames
            g_edge = self._edge_loss(pred_target_a, target_a) + self._edge_loss(pred_target_b, target_b)

            g_total = g_adv + self.lambda_l1 * g_l1 + self.lambda_edge * g_edge

        # Update G
        generator_gradients = tape.gradient(g_total, self.generator.trainable_variables)
        self.generator_optimizer.apply_gradients(zip(generator_gradients, self.generator.trainable_variables))

        # Update D1
        d1_gradients = tape.gradient(d1_loss, self.discriminator_1.trainable_variables)
        self.discriminator_1_optimizer.apply_gradients(zip(d1_gradients, self.discriminator_1.trainable_variables))

        # Update D3
        d3_gradients = tape.gradient(d3_loss, self.discriminator_3.trainable_variables)
        self.discriminator_3_optimizer.apply_gradients(zip(d3_gradients, self.discriminator_3.trainable_variables))

    def predict_dual_targets(self, primary_source_frame, secondary_source_frame=None, training=False):
        """
        Predicts two target frames from the configured temporal contract.

        4-frame contract input: (frame0, frame2)
        3-frame contract input: (frame1)
        """
        source_frames = [primary_source_frame]
        if self.is_four_frame_contract:
            if secondary_source_frame is None:
                raise ValueError("4-frame contract requires both source frames")
            source_frames.append(secondary_source_frame)

        source_input = tf.concat(source_frames, axis=-1)
        fake_pair = self.generator(source_input, training=training)
        return fake_pair[..., :3], fake_pair[..., 3:6]

    def predict_joint_frames(self, frame0, frame2, training=False):
        return self.predict_dual_targets(frame0, frame2, training=training)

    def select_examples_for_visualization(self, train_ds, test_ds):
        number_of_examples = 3

        train_examples = []
        test_examples = []

        train_ds_iter = train_ds.unbatch().take(number_of_examples).as_numpy_iterator()
        test_ds_iter = test_ds.shuffle(self.config.test_size).unbatch().take(number_of_examples).as_numpy_iterator()
        for c in range(number_of_examples):
            train_batch = next(train_ds_iter)
            train_example = tuple(train_batch)

            test_batch = next(test_ds_iter)
            test_example = tuple(test_batch)

            train_examples.append(train_example)
            test_examples.append(test_example)

        return train_examples + test_examples


class ExampleSampler(ABC):
    def __init__(self, config):
        self.config = config

    @abstractmethod
    def sample(self, batch, t):
        pass

    def random_target_index(self, batch_size):
        return tf.random.uniform(shape=[batch_size], maxval=self.config.number_of_domains, dtype=tf.int32)


class InputDropoutSampler(ExampleSampler):
    def __init__(self, config):
        super().__init__(config)
        # a list shape=(d, to_drop, ?, d) that is, per possible target pose index (first dimension),
        #     for each possible number of dropped inputs (second dimension): all permutations of a boolean array that
        #     (a) nullifies the target index and (b) nullifies a number of additional inputs equal to 0, 1 or 2
        #     (determined by inputs_to_drop).
        dropout_null_list = dataset_utils.create_input_dropout_index_list([1, 2, 3], self.config.number_of_domains)
        self.null_list = tf.ragged.constant(dropout_null_list, ragged_rank=2, dtype="bool")

    def select_number_of_inputs_to_drop(self, batch_size, dropout_null_list_for_target, t):
        return tf.random.uniform(shape=[batch_size],
                                 maxval=tf.shape(dropout_null_list_for_target[0])[0],
                                 dtype="int32")

    def sample(self, batch, t):
        batch_shape = tf.shape(batch)
        number_of_domains, batch_size = batch_shape[0], batch_shape[1]

        # reorders the batch from [d, b, s, s, c] to [B, D, s, s, c]
        batch = tf.transpose(batch, [1, 0, 2, 3, 4])

        # finds a random target side for each example in the batch
        # (shape=[b,]), eg, [0, 1, 3, 3]
        target_domain_index = self.random_target_index(batch_size)

        # applies input dropout as described in the CollaGAN paper and implemented in the code
        #  this is adapted from getBatch_RGB_varInp in CollaGAN
        #  a. randomly choose an input dropout mask such as [True, False, False, True]
        #     it is done by indexing the null_list dimension by dimension until we have
        #     a tensor with a boolean dropout mask per example in the batch (shape=[b, d])
        dropout_null_list_for_target = tf.gather(
            tf.tile(self.null_list[tf.newaxis, ...], [batch_size, 1, 1, 1, 1]),
            target_domain_index, batch_dims=1)
        # dropout_null_list_for_target (shape=[b, to_drop, ?, d])
        random_number_of_inputs_to_drop = self.select_number_of_inputs_to_drop(batch_size, dropout_null_list_for_target,
                                                                               t)
        dropout_null_list_for_target_and_number_of_inputs = tf.gather(dropout_null_list_for_target,
                                                                      random_number_of_inputs_to_drop,
                                                                      batch_dims=1)
        # dropout_null_list_for_target_and_number_of_inputs (shape=[b, ?, d])
        permutation_counts = tf.cast(dropout_null_list_for_target_and_number_of_inputs.row_lengths(), tf.float32)
        random_permutation_index = tf.cast(
            tf.floor(tf.random.uniform(shape=[batch_size]) * permutation_counts), tf.int32)
        input_dropout_mask = tf.gather(dropout_null_list_for_target_and_number_of_inputs,
                                       random_permutation_index,
                                       batch_dims=1)
        # input_dropout_mask (shape=[b, d])
        input_dropout_mask = tf.where(input_dropout_mask, 0., 1.)

        return batch, target_domain_index, input_dropout_mask


class BalancedInputDropoutSampler(InputDropoutSampler):
    def select_number_of_inputs_to_drop(self, batch_size, dropout_null_list_for_target, t):
        # 43% of the time, drop 3 inputs
        # 43% of the time, drop 2 inputs
        # 14% of the time, drop 1 inputs
        u = tf.random.uniform(shape=[batch_size])
        return tf.where(u < 0.43, 3, tf.where(u < 0.86, 2, 1)) - 1


class ConservativeInputDropoutSampler(InputDropoutSampler):
    def select_number_of_inputs_to_drop(self, batch_size, dropout_null_list_for_target, t):
        # 10% of the time, drop 3 inputs
        # 30% of the time, drop 2 inputs
        # 60% of the time, drop 1 inputs
        u = tf.random.uniform(shape=[batch_size])
        return tf.where(u < 0.1, 3, tf.where(u < 0.4, 2, 1)) - 1


class CurriculumLearningSampler(InputDropoutSampler):
    def __init__(self, config):
        super().__init__(config)
        self.balanced_sampler = BalancedInputDropoutSampler(config)

    def select_number_of_inputs_to_drop(self, batch_size, dropout_null_list_for_target, t):
        # start with easy (missing 1) samples, then move to harder ones
        # until 17% of the training, drop 1 inputs
        # until 33% of the training, drop 2 inputs
        # until 50% of the training, drop 3 inputs
        # remainder 50% of the training, drop randomly
        n = self.balanced_sampler.select_number_of_inputs_to_drop(batch_size, dropout_null_list_for_target, t) + 1
        return tf.where(t < 0.166667, 1, tf.where(t < 0.33333, 2, tf.where(t < 0.5, 3, n))) - 1


class SimpleSampler(ExampleSampler):
    def sample(self, batch, t):
        batch_shape = tf.shape(batch)
        number_of_domains, batch_size = batch_shape[0], batch_shape[1]

        # reorders the batch from [d, b, s, s, c] to [B, D, s, s, c]
        batch = tf.transpose(batch, [1, 0, 2, 3, 4])

        # finds a random target side for each example in the batch
        # (shape=[b,]), eg, [0, 1, 3, 3]
        target_domain_index = self.random_target_index(batch_size)

        # creates a mask (e {0, 1}) representing which inputs will be provided to the generator for each
        # example in the batch
        # (shape=[b, d]), eg, [[0, 1, 1, 1], ..., [1, 0, 1, 1]]
        input_dropout_mask = tf.one_hot(target_domain_index, number_of_domains)
        input_dropout_mask = tf.where(input_dropout_mask == 1., 0., 1.)

        return batch, target_domain_index, input_dropout_mask


class CycledSourceReplacer(ABC):
    def __init__(self, config):
        self.config = config

    @abstractmethod
    def replace(self, forward_target_domain, input_dropout_mask):
        pass


class ForwardOnlyCycledSourceReplacer(CycledSourceReplacer):
    def __init__(self, config):
        super().__init__(config)

    def replace(self, forward_target_domain, input_dropout_mask):
        number_of_domains = self.config.number_of_domains
        forward_target_domain_mask = tf.one_hot(forward_target_domain, number_of_domains,
                                                dtype=tf.bool, on_value=True, off_value=False)
        forward_target_domain_mask = forward_target_domain_mask[:, tf.newaxis, :, tf.newaxis, tf.newaxis, tf.newaxis]
        # the mask becomes of shape [b, 1, d, 1, 1, 1], which can be broadcast to the repeated_domain_images' shape
        return forward_target_domain_mask


class DroppedOutCycledSourceReplacer(CycledSourceReplacer):
    def __init__(self, config):
        super().__init__(config)

    def replace(self, forward_target_domain, input_dropout_mask):
        inverted_input_dropout_mask = tf.logical_not(tf.cast(input_dropout_mask, tf.bool))
        inverted_input_dropout_mask = inverted_input_dropout_mask[:, tf.newaxis, :, tf.newaxis, tf.newaxis, tf.newaxis]
        # the mask becomes of shape [b, 1, d, 1, 1, 1], which can be broadcast to the repeated_domain_images' shape

        return inverted_input_dropout_mask
