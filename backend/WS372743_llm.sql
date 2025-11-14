-- phpMyAdmin SQL Dump
-- version 5.2.2
-- https://www.phpmyadmin.net/
--
-- Host: localhost:3306
-- Generation Time: Nov 10, 2025 at 10:19 AM
-- Server version: 11.4.9-MariaDB-deb12
-- PHP Version: 8.4.12

SET SQL_MODE = "NO_AUTO_VALUE_ON_ZERO";
START TRANSACTION;
SET time_zone = "+00:00";


/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!40101 SET NAMES utf8mb4 */;

--
-- Database: `WS372743_llm`
--

-- --------------------------------------------------------

--
-- Table structure for table `benchmarks`
--

CREATE TABLE `benchmarks` (
  `id` int(11) NOT NULL,
  `name` varchar(255) NOT NULL,
  `benchmark_type` enum('embedding','retrieval','llm') NOT NULL,
  `owner_id` int(11) NOT NULL,
  `created_at` datetime NOT NULL,
  `chunk_size` int(11) DEFAULT NULL,
  `overlap` int(11) DEFAULT NULL,
  `model_name` varchar(500) DEFAULT NULL,
  `normalize_embeddings` int(11) DEFAULT 1,
  `enable_deduplication` int(11) DEFAULT 0,
  `dedup_strategy` varchar(50) DEFAULT 'exact',
  `dedup_threshold` int(11) DEFAULT 95,
  `chunk_size_min` int(11) DEFAULT 256,
  `chunk_size_max` int(11) DEFAULT 1024,
  `chunk_size_step` int(11) DEFAULT 256,
  `overlap_pct_min` int(11) DEFAULT 0,
  `overlap_pct_max` int(11) DEFAULT 20,
  `overlap_pct_step` int(11) DEFAULT 10,
  `top_k_min` int(11) DEFAULT 5,
  `top_k_max` int(11) DEFAULT 20,
  `top_k_step` int(11) DEFAULT 5,
  `similarity_metric` varchar(50) DEFAULT 'cosine',
  `retriever_model` varchar(500) DEFAULT 'tfidf',
  `vector_store_backend` varchar(100) DEFAULT 'faiss',
  `reranker_model` varchar(500) DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

--
-- Dumping data for table `benchmarks`
--

INSERT INTO `benchmarks` (`id`, `name`, `benchmark_type`, `owner_id`, `created_at`, `chunk_size`, `overlap`, `model_name`, `normalize_embeddings`, `enable_deduplication`, `dedup_strategy`, `dedup_threshold`, `chunk_size_min`, `chunk_size_max`, `chunk_size_step`, `overlap_pct_min`, `overlap_pct_max`, `overlap_pct_step`, `top_k_min`, `top_k_max`, `top_k_step`, `similarity_metric`, `retriever_model`, `vector_store_backend`, `reranker_model`) VALUES
(8, 'test', 'embedding', 1, '2025-11-04 10:27:23', NULL, NULL, NULL, 1, 0, 'exact', 95, 256, 1024, 256, 0, 20, 10, 5, 20, 5, 'cosine', 'tfidf', 'faiss', NULL),
(9, 'test', 'embedding', 2, '2025-11-04 10:31:25', NULL, NULL, 'sentence-transformers/all-MiniLM-L6-v2', 0, 0, 'exact', 95, 256, 1024, 256, 0, 30, 10, 5, 20, 5, 'cosine', 'tfidf', 'faiss', NULL),
(10, 'test', 'retrieval', 2, '2025-11-05 15:31:43', NULL, NULL, NULL, 1, 0, 'exact', 95, NULL, NULL, 128, NULL, NULL, 10, 5, 20, 5, 'cosine', 'tfidf', 'faiss', NULL),
(11, 'test', 'llm', 2, '2025-11-05 15:32:02', NULL, NULL, NULL, 1, 0, 'exact', 95, NULL, NULL, 128, NULL, NULL, 10, 5, 20, 5, 'cosine', 'tfidf', 'faiss', NULL);

-- --------------------------------------------------------

--
-- Table structure for table `runs`
--

CREATE TABLE `runs` (
  `id` int(11) NOT NULL,
  `benchmark_id` int(11) NOT NULL,
  `config` text NOT NULL,
  `results` text DEFAULT NULL,
  `status` enum('QUEUED','RUNNING','COMPLETED','FAILED') NOT NULL,
  `created_at` datetime NOT NULL,
  `completed_at` datetime DEFAULT NULL,
  `embedding_quality_score` int(11) DEFAULT NULL,
  `embedding_metrics` text DEFAULT NULL,
  `retrieval_config` text DEFAULT NULL,
  `retrieval_metrics` text DEFAULT NULL,
  `retrieval_quality_score` int(11) DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb3 COLLATE=utf8mb3_general_ci;

-- --------------------------------------------------------

--
-- Table structure for table `users`
--

CREATE TABLE `users` (
  `id` int(11) NOT NULL,
  `username` varchar(255) NOT NULL,
  `password_hash` varchar(255) NOT NULL,
  `created_at` datetime NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb3 COLLATE=utf8mb3_general_ci;

--
-- Dumping data for table `users`
--

INSERT INTO `users` (`id`, `username`, `password_hash`, `created_at`) VALUES
(1, 'bob', '$2b$12$O6oQYgk9yzTIA47SF8xGyeW41ZeeOgj3lMQ3R/pIzTjNA/X9qz6V.', '2025-11-03 11:20:32'),
(2, 'Anas2004@live.co.uk', '$2b$12$WG3WCE4F9C.Im/2Yrv0G0OeWRJIqfE6ADhESJFi4RFjaQbDmz02vu', '2025-11-03 13:20:11');

--
-- Indexes for dumped tables
--

--
-- Indexes for table `benchmarks`
--
ALTER TABLE `benchmarks`
  ADD PRIMARY KEY (`id`),
  ADD KEY `owner_id` (`owner_id`);

--
-- Indexes for table `runs`
--
ALTER TABLE `runs`
  ADD PRIMARY KEY (`id`),
  ADD KEY `ix_runs_id` (`id`),
  ADD KEY `runs_ibfk_1` (`benchmark_id`);

--
-- Indexes for table `users`
--
ALTER TABLE `users`
  ADD PRIMARY KEY (`id`),
  ADD UNIQUE KEY `ix_users_username` (`username`),
  ADD KEY `ix_users_id` (`id`);

--
-- AUTO_INCREMENT for dumped tables
--

--
-- AUTO_INCREMENT for table `benchmarks`
--
ALTER TABLE `benchmarks`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=12;

--
-- AUTO_INCREMENT for table `runs`
--
ALTER TABLE `runs`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=2;

--
-- AUTO_INCREMENT for table `users`
--
ALTER TABLE `users`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=3;

--
-- Constraints for dumped tables
--

--
-- Constraints for table `benchmarks`
--
ALTER TABLE `benchmarks`
  ADD CONSTRAINT `benchmarks_ibfk_1` FOREIGN KEY (`owner_id`) REFERENCES `users` (`id`);

--
-- Constraints for table `runs`
--
ALTER TABLE `runs`
  ADD CONSTRAINT `runs_ibfk_1` FOREIGN KEY (`benchmark_id`) REFERENCES `benchmarks` (`id`);
COMMIT;

/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
