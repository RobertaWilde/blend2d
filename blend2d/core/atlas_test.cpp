#include <blend2d/core/api-build_test_p.h>
#if defined(BL_TEST)

#include <blend2d/core/atlas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <thread>
#include <vector>

namespace bl::Tests {

using namespace bl::atlas;

static bool atlas_uv_close(const AtlasUV& lhs, const AtlasUV& rhs) noexcept {
  constexpr double epsilon = 1.0e-12;
  return std::fabs(lhs.u0 - rhs.u0) <= epsilon &&
         std::fabs(lhs.v0 - rhs.v0) <= epsilon &&
         std::fabs(lhs.u1 - rhs.u1) <= epsilon &&
         std::fabs(lhs.v1 - rhs.v1) <= epsilon;
}

static AtlasUV atlas_expected_uv(const AtlasRect& rect, uint32_t width, uint32_t height) {
  return AtlasUV{
      static_cast<double>(rect.x) / static_cast<double>(width),
      static_cast<double>(rect.y) / static_cast<double>(height),
      static_cast<double>(static_cast<uint64_t>(rect.x) + rect.w) / static_cast<double>(width),
      static_cast<double>(static_cast<uint64_t>(rect.y) + rect.h) / static_cast<double>(height)};
}

static std::vector<AtlasUV> atlas_capture_uvs(const Atlas& atlas) {
  std::vector<AtlasUV> result(atlas.occupied_blocks.size());
  for (const AtlasOccupiedBlock& block : atlas.occupied_blocks) {
    if (block.active) result[block.id] = block.uv;
  }
  return result;
}

static void atlas_check_tables(const Atlas& atlas) {
  EXPECT_EQ(atlas.buckets.size(), static_cast<size_t>(kBucketCount));

  for (const AtlasOccupiedBlock& block : atlas.occupied_blocks) {
    if (!block.active) continue;
    EXPECT_LT(block.bucket_id, kBucketCount);
    EXPECT_TRUE(block.rect.is_valid());
    EXPECT_LE(static_cast<uint64_t>(block.rect.x) + block.rect.w,
              static_cast<uint64_t>(atlas.width()));
    EXPECT_LE(static_cast<uint64_t>(block.rect.y) + block.rect.h,
              static_cast<uint64_t>(atlas.height()));
    EXPECT_TRUE(atlas_uv_close(block.uv,
                               atlas_expected_uv(block.rect, atlas.width(), atlas.height())));

    const std::vector<OccupiedBlockId>& occupied_ids =
        atlas.buckets[block.bucket_id].occupied_block_ids;
    EXPECT_TRUE(std::find(occupied_ids.begin(), occupied_ids.end(), block.id) != occupied_ids.end());
  }

  for (const AtlasFreeBlock& free_block : atlas.free_blocks) {
    if (!free_block.active) continue;
    EXPECT_LT(free_block.bucket_id, kBucketCount);
    EXPECT_EQ(free_block.bucket_id,
              Atlas::bucket_index_for_edge(std::max(free_block.rect.w, free_block.rect.h)));
    EXPECT_TRUE(free_block.rect.is_valid());

    const std::vector<FreeBlockId>& free_ids = atlas.buckets[free_block.bucket_id].free_block_ids;
    EXPECT_TRUE(std::find(free_ids.begin(), free_ids.end(), free_block.id) != free_ids.end());
  }

  for (size_t i = 0; i < atlas.occupied_blocks.size(); ++i) {
    if (!atlas.occupied_blocks[i].active) continue;
    for (size_t j = i + 1; j < atlas.occupied_blocks.size(); ++j) {
      if (!atlas.occupied_blocks[j].active) continue;
      EXPECT_FALSE(atlas.occupied_blocks[i].rect.intersects(atlas.occupied_blocks[j].rect));
    }
  }

  for (size_t i = 0; i < atlas.free_blocks.size(); ++i) {
    if (!atlas.free_blocks[i].active) continue;
    for (size_t j = i + 1; j < atlas.free_blocks.size(); ++j) {
      if (!atlas.free_blocks[j].active) continue;
      EXPECT_FALSE(atlas.free_blocks[i].rect.intersects(atlas.free_blocks[j].rect));
    }
  }
}

struct RecordingMigrationHandler final : AtlasMigrationHandler {
  std::vector<AtlasUV> external_uv;
  std::vector<AtlasUV> expected_uv;
  std::vector<uint32_t> move_ids;
  std::vector<uint32_t> rollback_ids;
  std::vector<uint32_t> move_counts;
  uint32_t omit_id = kInvalidOccupiedBlockId;
  uint32_t fail_move_id = kInvalidOccupiedBlockId;
  bool verify_omission = false;
  int move_calls = 0;

  explicit RecordingMigrationHandler(size_t block_count)
      : external_uv(block_count), expected_uv(block_count), move_counts(block_count, 0) {}

  AtlasStatus move(const AtlasRemap& remap) noexcept override {
    ++move_calls;
    move_ids.push_back(remap.block_id);
    if (remap.block_id < move_counts.size()) ++move_counts[remap.block_id];
    expected_uv[remap.block_id] = remap.new_uv;

    if (remap.block_id == fail_move_id) return AtlasStatus::MigrationFailed;
    if (remap.block_id != omit_id) external_uv[remap.block_id] = remap.new_uv;
    return AtlasStatus::Success;
  }

  AtlasStatus verify() noexcept override {
    if (!verify_omission) return AtlasStatus::Success;
    for (size_t id = 0; id < expected_uv.size(); ++id) {
      if (move_counts[id] != 0 && external_uv[id] != expected_uv[id])
        return AtlasStatus::RemapIncomplete;
    }
    return AtlasStatus::Success;
  }

  void rollback(const AtlasRemap& inverse_remap) noexcept override {
    rollback_ids.push_back(inverse_remap.block_id);
    if (inverse_remap.block_id < external_uv.size())
      external_uv[inverse_remap.block_id] = inverse_remap.new_uv;
  }
};

struct ConcurrentMigrationHandler final : AtlasMigrationHandler {
  std::promise<void>* entered_promise = nullptr;
  std::future<void>* release_future = nullptr;
  std::atomic<int> move_count{0};

  AtlasStatus move(const AtlasRemap&) noexcept override {
    if (move_count.fetch_add(1, std::memory_order_acq_rel) == 0) {
      entered_promise->set_value();
      release_future->wait();
    }
    return AtlasStatus::Success;
  }
};

UNIT(atlas_allocation_buckets_and_uv, BL_TEST_GROUP_CORE_CONTAINERS) {
  INFO("Atlas allocation uses size buckets and normalized UVs");

  Atlas atlas(256, 256);
  EXPECT_TRUE(atlas.valid());
  EXPECT_EQ(atlas.buckets.size(), static_cast<size_t>(kBucketCount));
  EXPECT_EQ(Atlas::bucket_index_for_edge(1), 0u);
  EXPECT_EQ(Atlas::bucket_index_for_edge(64), 6u);
  EXPECT_EQ(Atlas::bucket_index_for_edge(1024), 10u);

  OccupiedBlockId first_id = kInvalidOccupiedBlockId;
  AtlasRect first_rect;
  AtlasUV first_uv;
  EXPECT_EQ(atlas.allocate(64, 64, 1, &first_id, &first_rect, &first_uv),
            AtlasStatus::Success);
  EXPECT_EQ(first_id, 0u);
  EXPECT_EQ(first_rect, AtlasRect{0, 0, 64, 64});
  EXPECT_TRUE(atlas_uv_close(first_uv, AtlasUV{0.0, 0.0, 0.25, 0.25}));
  EXPECT_EQ(atlas.occupied_blocks[first_id].bucket_id, 6u);

  OccupiedBlockId second_id = kInvalidOccupiedBlockId;
  EXPECT_EQ(atlas.allocate(32, 48, 2, &second_id), AtlasStatus::Success);
  EXPECT_EQ(atlas.occupied_blocks[second_id].bucket_id, 5u);

  OccupiedBlockId third_id = kInvalidOccupiedBlockId;
  EXPECT_EQ(atlas.allocate(128, 16, 3, &third_id), AtlasStatus::Success);
  EXPECT_EQ(atlas.occupied_blocks[third_id].bucket_id, 7u);

  EXPECT_EQ(atlas.release(second_id), AtlasStatus::Success);
  EXPECT_EQ(atlas.release(second_id), AtlasStatus::NotFound);
  EXPECT_EQ(atlas.active_occupied_count(), 2u);
  atlas_check_tables(atlas);

  OccupiedBlockId replacement_id = kInvalidOccupiedBlockId;
  EXPECT_EQ(atlas.allocate(32, 32, 4, &replacement_id), AtlasStatus::Success);
  atlas_check_tables(atlas);
}

UNIT(atlas_defrag_rearranges_and_remaps_every_block, BL_TEST_GROUP_CORE_UTILITIES) {
  INFO("Defrag builds a plan, moves every occupied block and commits UV remaps");

  Atlas atlas(256, 256);
  std::vector<OccupiedBlockId> ids;
  for (uint32_t index = 0; index < 6; ++index) {
    const uint32_t width = 32 + (index % 3) * 16;
    const uint32_t height = 32 + ((index / 3) % 2) * 32;
    OccupiedBlockId id = kInvalidOccupiedBlockId;
    EXPECT_EQ(atlas.allocate(width, height, 100 + index, &id), AtlasStatus::Success);
    ids.push_back(id);
  }

  EXPECT_EQ(atlas.release(ids[1]), AtlasStatus::Success);
  EXPECT_EQ(atlas.release(ids[4]), AtlasStatus::Success);

  DefragPlan plan;
  EXPECT_EQ(atlas.create_defrag_plan(plan), AtlasStatus::Success);
  EXPECT_EQ(plan.remaps.size(), atlas.active_occupied_count());
  EXPECT_TRUE(atlas.can_defragment());

  RecordingMigrationHandler handler(atlas.occupied_blocks.size());
  handler.external_uv = atlas_capture_uvs(atlas);

  AtlasDefragStats stats;
  EXPECT_EQ(atlas.defragment(handler, AtlasDefragOptions{}, &stats), AtlasStatus::Success);
  EXPECT_EQ(handler.move_ids.size(), plan.remaps.size());
  EXPECT_EQ(stats.occupied_blocks, static_cast<uint32_t>(plan.remaps.size()));
  EXPECT_EQ(stats.remapped_blocks, static_cast<uint32_t>(plan.remaps.size()));
  EXPECT_GT(stats.total_ns, 0u);

  for (const AtlasOccupiedBlock& block : atlas.occupied_blocks) {
    if (!block.active) continue;
    EXPECT_EQ(handler.move_counts[block.id], 1u);
    EXPECT_TRUE(atlas_uv_close(handler.external_uv[block.id], block.uv));
  }
  atlas_check_tables(atlas);

  OccupiedBlockId new_id = kInvalidOccupiedBlockId;
  AtlasRect new_rect;
  EXPECT_EQ(atlas.allocate(16, 16, 777, &new_id, &new_rect), AtlasStatus::Success);
  EXPECT_TRUE(new_rect.is_valid());
  atlas_check_tables(atlas);
}

UNIT(atlas_boundary_block_larger_than_atlas, BL_TEST_GROUP_CORE_UTILITIES) {
  INFO("A request or planned block larger than the atlas is rejected before migration");

  Atlas atlas(128, 128);
  OccupiedBlockId id = kInvalidOccupiedBlockId;
  EXPECT_EQ(atlas.allocate(129, 128, 1, &id), AtlasStatus::BlockTooLarge);
  EXPECT_EQ(atlas.allocate(128, 129, 1, &id), AtlasStatus::BlockTooLarge);
  EXPECT_EQ(atlas.allocate(0, 128, 1, &id), AtlasStatus::InvalidArgument);
  EXPECT_EQ(atlas.allocate(128, 0, 1, &id), AtlasStatus::InvalidArgument);
  EXPECT_EQ(atlas.active_occupied_count(), 0u);

  Atlas oversized(64, 64);
  oversized.occupied_blocks.push_back(AtlasOccupiedBlock{
      0, Atlas::bucket_index_for_edge(100), AtlasRect{0, 0, 100, 10},
      AtlasUV{}, 1, 1, true});

  DefragPlan plan;
  EXPECT_EQ(oversized.create_defrag_plan(plan), AtlasStatus::BlockTooLarge);
  EXPECT_EQ(plan.status, AtlasStatus::BlockTooLarge);

  RecordingMigrationHandler handler(1);
  EXPECT_EQ(oversized.defragment(handler), AtlasStatus::BlockTooLarge);
  EXPECT_EQ(handler.move_calls, 0);
  EXPECT_EQ(oversized.occupied_blocks[0].rect.w, 100u);
  EXPECT_EQ(oversized.occupied_blocks[0].rect.h, 10u);
}

UNIT(atlas_boundary_fragmented_total_enough_but_no_contiguous, BL_TEST_GROUP_CORE_UTILITIES) {
  INFO("Aggregate free space is sufficient while every free rectangle is too small");

  Atlas atlas(16, 16);
  for (uint32_t row = 0; row < 4; ++row) {
    for (uint32_t column = 0; column < 4; ++column) {
      const AtlasRect cell{column * 4, row * 4, 4, 4};
      OccupiedBlockId id = kInvalidOccupiedBlockId;
      EXPECT_EQ(atlas.allocate_at(cell, static_cast<uint64_t>(row * 4 + column), &id),
                AtlasStatus::Success);
      EXPECT_EQ(id, static_cast<OccupiedBlockId>(row * 4 + column));
    }
  }

  EXPECT_EQ(atlas.release(0), AtlasStatus::Success);
  EXPECT_EQ(atlas.release(2), AtlasStatus::Success);
  EXPECT_EQ(atlas.release(8), AtlasStatus::Success);
  EXPECT_EQ(atlas.release(10), AtlasStatus::Success);

  EXPECT_EQ(atlas.total_free_area(), 64u);
  EXPECT_EQ(atlas.active_occupied_count(), 12u);

  OccupiedBlockId request_id = kInvalidOccupiedBlockId;
  AtlasRect request_rect;
  EXPECT_EQ(atlas.allocate(8, 8, 1, &request_id, &request_rect),
            AtlasStatus::NoContiguousSpace);
  EXPECT_EQ(atlas.active_occupied_count(), 12u);

  const AtlasDefragOptions reserve{8, 8};
  DefragPlan plan;
  EXPECT_EQ(atlas.create_defrag_plan(plan, reserve), AtlasStatus::Success);
  EXPECT_EQ(plan.remaps.size(), 12u);
  EXPECT_EQ(plan.free_area, 64u);

  RecordingMigrationHandler handler(atlas.occupied_blocks.size());
  handler.external_uv = atlas_capture_uvs(atlas);
  EXPECT_EQ(atlas.defragment(handler, reserve), AtlasStatus::Success);
  atlas_check_tables(atlas);

  for (const AtlasOccupiedBlock& block : atlas.occupied_blocks) {
    if (!block.active) continue;
    EXPECT_EQ(handler.move_counts[block.id], 1u);
    EXPECT_TRUE(atlas_uv_close(handler.external_uv[block.id], block.uv));
  }

  OccupiedBlockId reserved_id = kInvalidOccupiedBlockId;
  AtlasRect reserved_rect;
  AtlasUV reserved_uv;
  EXPECT_EQ(atlas.allocate(8, 8, 2, &reserved_id, &reserved_rect, &reserved_uv),
            AtlasStatus::Success);
  EXPECT_EQ(reserved_rect, AtlasRect{8, 8, 8, 8});
  EXPECT_TRUE(atlas_uv_close(reserved_uv, AtlasUV{0.5, 0.5, 1.0, 1.0}));
  atlas_check_tables(atlas);
}

UNIT(atlas_boundary_uv_remap_omission_rollback, BL_TEST_GROUP_CORE_UTILITIES) {
  INFO("A skipped UV update is verified and the whole migration is rolled back");

  Atlas atlas(32, 32);
  const AtlasRect positions[4] = {
      AtlasRect{0, 0, 8, 8}, AtlasRect{16, 0, 8, 8},
      AtlasRect{0, 16, 8, 8}, AtlasRect{16, 16, 8, 8}};
  for (uint32_t id = 0; id < 4; ++id) {
    OccupiedBlockId allocated = kInvalidOccupiedBlockId;
    EXPECT_EQ(atlas.allocate_at(positions[id], id + 1, &allocated), AtlasStatus::Success);
    EXPECT_EQ(allocated, id);
  }

  const std::vector<AtlasOccupiedBlock> before = atlas.occupied_blocks;

  RecordingMigrationHandler handler(4);
  handler.external_uv = atlas_capture_uvs(atlas);
  handler.omit_id = 1;
  handler.verify_omission = true;

  EXPECT_EQ(atlas.defragment(handler), AtlasStatus::RemapIncomplete);
  EXPECT_EQ(handler.move_ids.size(), 4u);
  EXPECT_EQ(handler.rollback_ids, std::vector<uint32_t>{3, 2, 1, 0});

  for (uint32_t id = 0; id < 4; ++id) {
    EXPECT_EQ(atlas.occupied_blocks[id].rect, before[id].rect);
    EXPECT_TRUE(atlas_uv_close(atlas.occupied_blocks[id].uv, before[id].uv));
    EXPECT_TRUE(atlas_uv_close(handler.external_uv[id], before[id].uv));
  }

  OccupiedBlockId new_id = kInvalidOccupiedBlockId;
  EXPECT_EQ(atlas.allocate(4, 4, 9, &new_id), AtlasStatus::Success);
  atlas_check_tables(atlas);
}

UNIT(atlas_defrag_move_failure_rolls_back_previous_remaps, BL_TEST_GROUP_CORE_UTILITIES) {
  INFO("A migration callback failure rolls back already applied remaps in reverse order");

  Atlas atlas(64, 64);
  for (uint32_t id = 0; id < 4; ++id) {
    OccupiedBlockId allocated = kInvalidOccupiedBlockId;
    EXPECT_EQ(atlas.allocate_at(AtlasRect{id * 8, 0, 8, 8}, id, &allocated),
              AtlasStatus::Success);
  }
  const std::vector<AtlasOccupiedBlock> before = atlas.occupied_blocks;

  RecordingMigrationHandler handler(4);
  handler.external_uv = atlas_capture_uvs(atlas);
  handler.fail_move_id = 2;

  EXPECT_EQ(atlas.defragment(handler), AtlasStatus::MigrationFailed);
  EXPECT_EQ(handler.move_ids, std::vector<uint32_t>{0, 1, 2});
  EXPECT_EQ(handler.rollback_ids, std::vector<uint32_t>{2, 1, 0});

  for (uint32_t id = 0; id < 4; ++id) {
    EXPECT_EQ(atlas.occupied_blocks[id].rect, before[id].rect);
    EXPECT_TRUE(atlas_uv_close(atlas.occupied_blocks[id].uv, before[id].uv));
  }
}

UNIT(atlas_boundary_allocation_during_defrag, BL_TEST_GROUP_THREADING) {
  INFO("A concurrent allocation waits for compaction and observes the committed table");

  Atlas atlas(512, 512);
  for (uint32_t index = 0; index < 8; ++index)
    EXPECT_EQ(atlas.allocate(64, 64, 100 + index), AtlasStatus::Success);

  std::promise<void> entered_promise;
  std::future<void> entered_future = entered_promise.get_future();
  std::promise<void> release_promise;
  std::future<void> release_future = release_promise.get_future();

  ConcurrentMigrationHandler handler;
  handler.entered_promise = &entered_promise;
  handler.release_future = &release_future;

  auto defrag_future = std::async(std::launch::async, [&atlas, &handler]() {
    return atlas.defragment(handler);
  });

  EXPECT_EQ(entered_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

  std::atomic<bool> allocation_started{false};
  struct AllocationResult {
    AtlasStatus status;
    OccupiedBlockId id;
    AtlasRect rect;
    AtlasUV uv;
  };

  auto allocation_future = std::async(std::launch::async, [&atlas, &allocation_started]() {
    allocation_started.store(true, std::memory_order_release);
    AllocationResult result{AtlasStatus::InvalidArgument, kInvalidOccupiedBlockId,
                            AtlasRect{}, AtlasUV{}};
    result.status = atlas.allocate(128, 128, 4242, &result.id, &result.rect, &result.uv);
    return result;
  });

  for (int wait_iteration = 0; wait_iteration < 1000 && !allocation_started.load();
       ++wait_iteration) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_TRUE(allocation_started.load());
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  release_promise.set_value();

  EXPECT_EQ(defrag_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  EXPECT_EQ(defrag_future.get(), AtlasStatus::Success);
  EXPECT_EQ(allocation_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);

  const AllocationResult allocation = allocation_future.get();
  EXPECT_EQ(allocation.status, AtlasStatus::Success);
  EXPECT_EQ(allocation.rect, AtlasRect{0, 64, 128, 128});

  AtlasOccupiedBlock block;
  EXPECT_EQ(atlas.get_block(allocation.id, &block), AtlasStatus::Success);
  EXPECT_EQ(block.tag, 4242u);
  EXPECT_EQ(block.rect, allocation.rect);
  atlas_check_tables(atlas);
}

UNIT(atlas_performance_10000_blocks_defrag_under_100ms, BL_TEST_GROUP_CORE_UTILITIES) {
  INFO("10,000 occupied blocks must be planned, remapped and committed within 100 ms");

  constexpr uint32_t kBlockCount = 10000;
  constexpr uint32_t kAtlasSize = 16384;

  Atlas atlas(kAtlasSize, kAtlasSize);
  for (uint32_t id = 0; id < kBlockCount; ++id) {
    const uint32_t width = 32 + (id % 7) * 16;
    const uint32_t height = 32 + ((id / 7) % 5) * 16;
    const uint32_t x = (id * 131u) % (kAtlasSize - width);
    const uint32_t y = (id * 197u) % (kAtlasSize - height);

    AtlasOccupiedBlock block{};
    block.id = id;
    block.bucket_id = Atlas::bucket_index_for_edge(std::max(width, height));
    block.rect = AtlasRect{x, y, width, height};
    block.uv = atlas_expected_uv(block.rect, kAtlasSize, kAtlasSize);
    block.tag = id;
    block.generation = 1;
    block.active = true;
    atlas.occupied_blocks.push_back(block);
  }

  RecordingMigrationHandler handler(kBlockCount);
  AtlasDefragStats stats;
  const auto begin = std::chrono::steady_clock::now();
  const AtlasStatus status = atlas.defragment(handler, AtlasDefragOptions{}, &stats);
  const auto end = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(end - begin).count();

  INFO("atlas defrag: %.3f ms total (plan %.3f, migrate %.3f, commit %.3f)",
       elapsed_ms,
       static_cast<double>(stats.plan_ns) / 1.0e6,
       static_cast<double>(stats.migrate_ns) / 1.0e6,
       static_cast<double>(stats.commit_ns) / 1.0e6);

  EXPECT_EQ(status, AtlasStatus::Success);
  EXPECT_EQ(handler.move_ids.size(), static_cast<size_t>(kBlockCount));
  EXPECT_EQ(atlas.active_occupied_count(), static_cast<size_t>(kBlockCount));
  EXPECT_LT(elapsed_ms, 100.0);
  EXPECT_LT(stats.total_ns, UINT64_C(100) * 1000000);

  size_t bucket_occupied_count = 0;
  for (const AtlasBucket& bucket : atlas.buckets)
    bucket_occupied_count += bucket.occupied_block_ids.size();
  EXPECT_EQ(bucket_occupied_count, static_cast<size_t>(kBlockCount));

  for (const AtlasOccupiedBlock& block : atlas.occupied_blocks) {
    EXPECT_EQ(handler.move_counts[block.id], 1u);
    EXPECT_LE(static_cast<uint64_t>(block.rect.x) + block.rect.w,
              static_cast<uint64_t>(kAtlasSize));
    EXPECT_LE(static_cast<uint64_t>(block.rect.y) + block.rect.h,
              static_cast<uint64_t>(kAtlasSize));
    EXPECT_TRUE(atlas_uv_close(block.uv,
                               atlas_expected_uv(block.rect, kAtlasSize, kAtlasSize)));
  }
}

} // namespace bl::Tests

#endif // BL_TEST
