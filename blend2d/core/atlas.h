#ifndef BLEND2D_CORE_ATLAS_H_INCLUDED
#define BLEND2D_CORE_ATLAS_H_INCLUDED

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace bl::atlas {

inline constexpr uint32_t kBucketCount = 32;
inline constexpr uint32_t kInvalidFreeBlockId = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kInvalidOccupiedBlockId = std::numeric_limits<uint32_t>::max();

enum class AtlasStatus : uint32_t {
  Success = 0,
  InvalidArgument,
  NotFound,
  BlockTooLarge,
  OutOfMemory,
  NoContiguousSpace,
  DefragNotFeasible,
  MigrationFailed,
  RemapIncomplete,
  RollbackFailed,
  Busy
};

inline const char* atlas_status_name(AtlasStatus status) noexcept {
  switch (status) {
    case AtlasStatus::Success: return "Success";
    case AtlasStatus::InvalidArgument: return "InvalidArgument";
    case AtlasStatus::NotFound: return "NotFound";
    case AtlasStatus::BlockTooLarge: return "BlockTooLarge";
    case AtlasStatus::OutOfMemory: return "OutOfMemory";
    case AtlasStatus::NoContiguousSpace: return "NoContiguousSpace";
    case AtlasStatus::DefragNotFeasible: return "DefragNotFeasible";
    case AtlasStatus::MigrationFailed: return "MigrationFailed";
    case AtlasStatus::RemapIncomplete: return "RemapIncomplete";
    case AtlasStatus::RollbackFailed: return "RollbackFailed";
    case AtlasStatus::Busy: return "Busy";
  }
  return "Unknown";
}

struct AtlasRect {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t w = 0;
  uint32_t h = 0;

  constexpr bool is_valid() const noexcept { return w > 0 && h > 0; }

  constexpr uint64_t area() const noexcept {
    return static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
  }

  bool operator==(const AtlasRect& other) const noexcept {
    return x == other.x && y == other.y && w == other.w && h == other.h;
  }

  bool operator!=(const AtlasRect& other) const noexcept { return !(*this == other); }

  bool intersects(const AtlasRect& other) const noexcept {
    uint64_t x1 = static_cast<uint64_t>(x);
    uint64_t y1 = static_cast<uint64_t>(y);
    uint64_t x2 = x1 + w;
    uint64_t y2 = y1 + h;
    uint64_t ox1 = static_cast<uint64_t>(other.x);
    uint64_t oy1 = static_cast<uint64_t>(other.y);
    uint64_t ox2 = ox1 + other.w;
    uint64_t oy2 = oy1 + other.h;
    return x1 < ox2 && ox1 < x2 && y1 < oy2 && oy1 < y2;
  }
};

struct AtlasUV {
  double u0 = 0.0;
  double v0 = 0.0;
  double u1 = 0.0;
  double v1 = 0.0;

  bool operator==(const AtlasUV& other) const noexcept {
    return u0 == other.u0 && v0 == other.v0 && u1 == other.u1 && v1 == other.v1;
  }
};

using FreeBlockId = uint32_t;
using OccupiedBlockId = uint32_t;
using BucketId = uint32_t;

//! Size bucket table. Bucket `id` classifies a rectangle by the exponent of its longer edge.
struct AtlasBucket {
  BucketId id = 0;
  uint32_t min_edge = 0;
  uint32_t max_edge = 0;
  std::vector<FreeBlockId> free_block_ids;
  std::vector<OccupiedBlockId> occupied_block_ids;
};

//! Free-block table record. IDs are indices into `Atlas::free_blocks`.
struct AtlasFreeBlock {
  FreeBlockId id = kInvalidFreeBlockId;
  BucketId bucket_id = 0;
  AtlasRect rect;
  bool active = false;
};

//! Occupied-block table record. IDs are stable indices into `Atlas::occupied_blocks`.
struct AtlasOccupiedBlock {
  OccupiedBlockId id = kInvalidOccupiedBlockId;
  BucketId bucket_id = 0;
  AtlasRect rect;
  AtlasUV uv;
  uint64_t tag = 0;
  uint32_t generation = 0;
  bool active = false;
};

struct AtlasRemap {
  OccupiedBlockId block_id = kInvalidOccupiedBlockId;
  AtlasRect old_rect;
  AtlasRect new_rect;
  AtlasUV old_uv;
  AtlasUV new_uv;
  bool moved = false;
};

struct AtlasDefragOptions {
  //! When non-zero, the planner reserves a contiguous rectangle of this size for a pending allocation.
  uint32_t reserve_width = 0;
  uint32_t reserve_height = 0;
};

struct DefragPlan {
  AtlasStatus status = AtlasStatus::Success;
  std::vector<AtlasRemap> remaps;
  std::vector<AtlasRect> free_rects;
  uint32_t compact_width = 0;
  uint32_t compact_height = 0;
  uint64_t occupied_area = 0;
  uint64_t free_area = 0;
};

struct AtlasDefragStats {
  uint32_t occupied_blocks = 0;
  uint32_t remapped_blocks = 0;
  uint32_t moved_blocks = 0;
  uint64_t plan_ns = 0;
  uint64_t migrate_ns = 0;
  uint64_t commit_ns = 0;
  uint64_t total_ns = 0;
};

//! Application-side migration hook. Implementations copy texels and propagate UVs to vertex data.
class AtlasMigrationHandler {
public:
  virtual ~AtlasMigrationHandler() = default;

  //! Called once for every occupied block, in deterministic migration order.
  virtual AtlasStatus move(const AtlasRemap& remap) noexcept = 0;

  //! Optional whole-plan validation, useful for detecting a skipped UV update.
  virtual AtlasStatus verify() noexcept { return AtlasStatus::Success; }

  //! Called in reverse order with an old/new swapped remap after a failed migration or verification.
  virtual void rollback(const AtlasRemap& inverse_remap) noexcept { (void)inverse_remap; }
};

//! Rectangular texture atlas with size buckets, free/occupied tables and transactional compaction.
class Atlas {
public:
  std::vector<AtlasBucket> buckets;
  std::vector<AtlasFreeBlock> free_blocks;
  std::vector<AtlasOccupiedBlock> occupied_blocks;

  explicit Atlas(uint32_t width, uint32_t height) noexcept
      : width_(width), height_(height) {
    buckets.reserve(kBucketCount);
    for (uint32_t bucket_id = 0; bucket_id < kBucketCount; ++bucket_id) {
      AtlasBucket bucket;
      bucket.id = bucket_id;
      bucket.min_edge = static_cast<uint32_t>(UINT32_C(1) << bucket_id);
      if (bucket_id + 1 < kBucketCount)
        bucket.max_edge = static_cast<uint32_t>((UINT64_C(1) << (bucket_id + 1)) - 1);
      else
        bucket.max_edge = std::numeric_limits<uint32_t>::max();
      buckets.push_back(bucket);
    }

    if (width > 0 && height > 0) {
      add_free_block_locked(AtlasRect{0, 0, width, height});
    }
  }

  Atlas(const Atlas&) = delete;
  Atlas& operator=(const Atlas&) = delete;

  uint32_t width() const noexcept { return width_; }
  uint32_t height() const noexcept { return height_; }
  bool valid() const noexcept { return width_ > 0 && height_ > 0; }

  static uint32_t bucket_index_for_edge(uint32_t edge) noexcept {
    uint32_t bucket_id = 0;
    while (bucket_id + 1 < kBucketCount &&
           (UINT64_C(1) << (bucket_id + 1)) <= static_cast<uint64_t>(edge)) {
      ++bucket_id;
    }
    return bucket_id;
  }

  AtlasStatus allocate(uint32_t width, uint32_t height, uint64_t tag,
                       OccupiedBlockId* out_id = nullptr,
                       AtlasRect* out_rect = nullptr,
                       AtlasUV* out_uv = nullptr) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!valid()) return AtlasStatus::InvalidArgument;
    if (width == 0 || height == 0) return AtlasStatus::InvalidArgument;
    if (width > width_ || height > height_) return AtlasStatus::BlockTooLarge;

    const uint32_t request_bucket = bucket_index_for_edge(std::max(width, height));
    FreeBlockId best = kInvalidFreeBlockId;
    uint64_t best_area_waste = std::numeric_limits<uint64_t>::max();
    uint32_t best_side_waste = std::numeric_limits<uint32_t>::max();

    for (uint32_t bucket_id = request_bucket; bucket_id < kBucketCount; ++bucket_id) {
      for (FreeBlockId free_id : buckets[bucket_id].free_block_ids) {
        if (free_id >= free_blocks.size()) continue;
        const AtlasFreeBlock& free_block = free_blocks[free_id];
        if (!free_block.active || free_block.bucket_id != bucket_id) continue;
        if (free_block.rect.w < width || free_block.rect.h < height) continue;

        const uint64_t area_waste = free_block.rect.area() - static_cast<uint64_t>(width) * height;
        const uint32_t side_waste = std::max(free_block.rect.w - width,
                                            free_block.rect.h - height);
        if (best == kInvalidFreeBlockId ||
            area_waste < best_area_waste ||
            (area_waste == best_area_waste && side_waste < best_side_waste) ||
            (area_waste == best_area_waste && side_waste == best_side_waste && free_id < best)) {
          best = free_id;
          best_area_waste = area_waste;
          best_side_waste = side_waste;
        }
      }
    }

    if (best == kInvalidFreeBlockId) {
      uint64_t free_area = 0;
      for (const AtlasFreeBlock& free_block : free_blocks) {
        if (free_block.active) free_area += free_block.rect.area();
      }
      return free_area >= static_cast<uint64_t>(width) * height
                 ? AtlasStatus::NoContiguousSpace
                 : AtlasStatus::OutOfMemory;
    }

    const AtlasRect placed{free_blocks[best].rect.x, free_blocks[best].rect.y, width, height};
    return place_rect_locked(placed, tag, request_bucket, out_id, out_rect, out_uv);
  }

  //! Places a block at an explicit rectangle. Primarily useful for deterministic packing and tests.
  AtlasStatus allocate_at(const AtlasRect& rect, uint64_t tag,
                          OccupiedBlockId* out_id = nullptr,
                          AtlasUV* out_uv = nullptr) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!valid() || !rect.is_valid()) return AtlasStatus::InvalidArgument;
    if (rect.w > width_ || rect.h > height_) return AtlasStatus::BlockTooLarge;
    if (static_cast<uint64_t>(rect.x) + rect.w > width_ ||
        static_cast<uint64_t>(rect.y) + rect.h > height_) {
      return AtlasStatus::InvalidArgument;
    }
    return place_rect_locked(rect, tag, bucket_index_for_edge(std::max(rect.w, rect.h)),
                              out_id, nullptr, out_uv);
  }

  AtlasStatus release(OccupiedBlockId block_id) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!valid() || block_id >= occupied_blocks.size()) return AtlasStatus::NotFound;
    AtlasOccupiedBlock& block = occupied_blocks[block_id];
    if (!block.active) return AtlasStatus::NotFound;

    const AtlasRect rect = block.rect;
    block.active = false;
    add_free_block_locked(rect);
    coalesce_free_blocks_locked();
    return AtlasStatus::Success;
  }

  AtlasStatus get_block(OccupiedBlockId block_id, AtlasOccupiedBlock* out_block) const {
    std::lock_guard<std::mutex> guard(mutex_);
    if (block_id >= occupied_blocks.size()) return AtlasStatus::NotFound;
    if (out_block != nullptr) *out_block = occupied_blocks[block_id];
    return AtlasStatus::Success;
  }

  uint64_t total_free_area() const {
    std::lock_guard<std::mutex> guard(mutex_);
    uint64_t result = 0;
    for (const AtlasFreeBlock& free_block : free_blocks) {
      if (free_block.active) result += free_block.rect.area();
    }
    return result;
  }

  size_t active_occupied_count() const {
    std::lock_guard<std::mutex> guard(mutex_);
    size_t result = 0;
    for (const AtlasOccupiedBlock& block : occupied_blocks) {
      if (block.active) ++result;
    }
    return result;
  }

  AtlasStatus create_defrag_plan(DefragPlan& plan,
                                 const AtlasDefragOptions& options = AtlasDefragOptions{}) const {
    std::lock_guard<std::mutex> guard(mutex_);
    return build_defrag_plan_locked(plan, options);
  }

  bool can_defragment(const AtlasDefragOptions& options = AtlasDefragOptions{}) const {
    DefragPlan plan;
    return create_defrag_plan(plan, options) == AtlasStatus::Success;
  }

  AtlasStatus defragment(AtlasMigrationHandler& handler,
                         const AtlasDefragOptions& options = AtlasDefragOptions{},
                         AtlasDefragStats* stats = nullptr) {
    const uint64_t start_ns = now_ns();
    std::lock_guard<std::mutex> guard(mutex_);

    DefragPlan plan;
    AtlasStatus status = build_defrag_plan_locked(plan, options);
    if (status != AtlasStatus::Success) {
      if (stats != nullptr) {
        *stats = AtlasDefragStats{};
        stats->total_ns = now_ns() - start_ns;
      }
      return status;
    }

    const uint64_t plan_ns_end = now_ns();
    uint32_t moved_count = 0;
    for (size_t index = 0; index < plan.remaps.size(); ++index) {
      const AtlasRemap& remap = plan.remaps[index];
      AtlasStatus move_status = handler.move(remap);
      if (move_status != AtlasStatus::Success) {
        rollback_remap_range(handler, plan.remaps, index);
        if (stats != nullptr) {
          stats->occupied_blocks = static_cast<uint32_t>(plan.remaps.size());
          stats->remapped_blocks = static_cast<uint32_t>(index);
          stats->moved_blocks = moved_count;
          stats->plan_ns = plan_ns_end - start_ns;
          stats->migrate_ns = now_ns() - plan_ns_end;
          stats->total_ns = now_ns() - start_ns;
        }
        return move_status;
      }
      if (remap.moved) ++moved_count;
    }

    const uint64_t migrate_ns_end = now_ns();
    AtlasStatus verify_status = handler.verify();
    if (verify_status != AtlasStatus::Success) {
      if (!plan.remaps.empty())
        rollback_remap_range(handler, plan.remaps, plan.remaps.size() - 1);
      if (stats != nullptr) {
        stats->occupied_blocks = static_cast<uint32_t>(plan.remaps.size());
        stats->remapped_blocks = static_cast<uint32_t>(plan.remaps.size());
        stats->moved_blocks = moved_count;
        stats->plan_ns = plan_ns_end - start_ns;
        stats->migrate_ns = migrate_ns_end - plan_ns_end;
        stats->total_ns = now_ns() - start_ns;
      }
      return verify_status;
    }

    commit_defrag_plan_locked(plan);
    const uint64_t commit_ns_end = now_ns();

    if (stats != nullptr) {
      stats->occupied_blocks = static_cast<uint32_t>(plan.remaps.size());
      stats->remapped_blocks = static_cast<uint32_t>(plan.remaps.size());
      stats->moved_blocks = moved_count;
      stats->plan_ns = plan_ns_end - start_ns;
      stats->migrate_ns = migrate_ns_end - plan_ns_end;
      stats->commit_ns = commit_ns_end - migrate_ns_end;
      stats->total_ns = commit_ns_end - start_ns;
    }
    return AtlasStatus::Success;
  }

private:
  struct ShelfInfo {
    uint32_t y = 0;
    uint32_t height = 0;
    uint32_t end_x = 0;
    uint32_t right = 0;
    uint32_t region_bottom = 0;
  };

  struct PlacementInfo {
    OccupiedBlockId block_id = kInvalidOccupiedBlockId;
    AtlasRect target;
    uint32_t shelf_index = 0;
  };

  struct PackRegion {
    AtlasRect bounds;
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t shelf_height = 0;
    uint32_t current_shelf = 0;
    bool has_shelf = false;
  };

  mutable std::mutex mutex_;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t generation_ = 0;

  static uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  static AtlasUV make_uv(const AtlasRect& rect, uint32_t width, uint32_t height) noexcept {
    const double inv_width = 1.0 / static_cast<double>(width);
    const double inv_height = 1.0 / static_cast<double>(height);
    return AtlasUV{
        static_cast<double>(rect.x) * inv_width,
        static_cast<double>(rect.y) * inv_height,
        static_cast<double>(static_cast<uint64_t>(rect.x) + rect.w) * inv_width,
        static_cast<double>(static_cast<uint64_t>(rect.y) + rect.h) * inv_height};
  }

  static AtlasRemap invert_remap(const AtlasRemap& remap) noexcept {
    AtlasRemap inverse = remap;
    std::swap(inverse.old_rect, inverse.new_rect);
    std::swap(inverse.old_uv, inverse.new_uv);
    inverse.moved = remap.moved;
    return inverse;
  }

  static void rollback_remap_range(AtlasMigrationHandler& handler,
                                   const std::vector<AtlasRemap>& remaps,
                                   size_t last_index) noexcept {
    if (remaps.empty()) return;
    const size_t last = std::min(last_index, remaps.size() - 1);
    for (size_t offset = last + 1; offset > 0; --offset) {
      handler.rollback(invert_remap(remaps[offset - 1]));
    }
  }

  void add_free_block_locked(const AtlasRect& rect) {
    if (!rect.is_valid()) return;
    AtlasFreeBlock block;
    block.id = static_cast<FreeBlockId>(free_blocks.size());
    block.bucket_id = bucket_index_for_edge(std::max(rect.w, rect.h));
    block.rect = rect;
    block.active = true;
    free_blocks.push_back(block);
    buckets[block.bucket_id].free_block_ids.push_back(block.id);
  }

  static void subtract_free_rect(const AtlasRect& free_rect,
                                 const AtlasRect& cut,
                                 std::vector<AtlasRect>& pieces) {
    const uint64_t fx0 = free_rect.x;
    const uint64_t fy0 = free_rect.y;
    const uint64_t fx1 = fx0 + free_rect.w;
    const uint64_t fy1 = fy0 + free_rect.h;
    const uint64_t cx0 = cut.x;
    const uint64_t cy0 = cut.y;
    const uint64_t cx1 = cx0 + cut.w;
    const uint64_t cy1 = cy0 + cut.h;

    const uint64_t ix0 = std::max(fx0, cx0);
    const uint64_t iy0 = std::max(fy0, cy0);
    const uint64_t ix1 = std::min(fx1, cx1);
    const uint64_t iy1 = std::min(fy1, cy1);

    if (ix0 >= ix1 || iy0 >= iy1) {
      pieces.push_back(free_rect);
      return;
    }

    const AtlasRect intersection{
        static_cast<uint32_t>(ix0), static_cast<uint32_t>(iy0),
        static_cast<uint32_t>(ix1 - ix0), static_cast<uint32_t>(iy1 - iy0)};

    if (intersection.x > free_rect.x) {
      pieces.push_back(AtlasRect{free_rect.x, free_rect.y,
                                  static_cast<uint32_t>(intersection.x - free_rect.x), free_rect.h});
    }
    const uint64_t intersection_x1 = static_cast<uint64_t>(intersection.x) + intersection.w;
    if (intersection_x1 < fx1) {
      pieces.push_back(AtlasRect{static_cast<uint32_t>(intersection_x1), free_rect.y,
                                 static_cast<uint32_t>(fx1 - intersection_x1), free_rect.h});
    }
    if (intersection.y > free_rect.y) {
      pieces.push_back(AtlasRect{intersection.x, free_rect.y, intersection.w,
                                 static_cast<uint32_t>(intersection.y - free_rect.y)});
    }
    const uint64_t intersection_y1 = static_cast<uint64_t>(intersection.y) + intersection.h;
    if (intersection_y1 < fy1) {
      pieces.push_back(AtlasRect{intersection.x, static_cast<uint32_t>(intersection_y1),
                                 intersection.w, static_cast<uint32_t>(fy1 - intersection_y1)});
    }
  }

  static bool merge_rects(const AtlasRect& first, const AtlasRect& second, AtlasRect& merged) {
    if (first.y == second.y && first.h == second.h) {
      const uint64_t first_right = static_cast<uint64_t>(first.x) + first.w;
      const uint64_t second_right = static_cast<uint64_t>(second.x) + second.w;
      if (first_right == second.x) {
        merged = AtlasRect{first.x, first.y,
                           static_cast<uint32_t>(static_cast<uint64_t>(first.w) + second.w), first.h};
        return true;
      }
      if (second_right == first.x) {
        merged = AtlasRect{second.x, first.y,
                           static_cast<uint32_t>(static_cast<uint64_t>(first.w) + second.w), first.h};
        return true;
      }
    }
    if (first.x == second.x && first.w == second.w) {
      const uint64_t first_bottom = static_cast<uint64_t>(first.y) + first.h;
      const uint64_t second_bottom = static_cast<uint64_t>(second.y) + second.h;
      if (first_bottom == second.y) {
        merged = AtlasRect{first.x, first.y, first.w,
                           static_cast<uint32_t>(static_cast<uint64_t>(first.h) + second.h)};
        return true;
      }
      if (second_bottom == first.y) {
        merged = AtlasRect{first.x, second.y, first.w,
                           static_cast<uint32_t>(static_cast<uint64_t>(first.h) + second.h)};
        return true;
      }
    }
    return false;
  }

  void coalesce_free_blocks_locked() {
    bool merged_any = true;
    while (merged_any) {
      merged_any = false;
      for (size_t i = 0; i < free_blocks.size() && !merged_any; ++i) {
        if (!free_blocks[i].active) continue;
        for (size_t j = i + 1; j < free_blocks.size(); ++j) {
          if (!free_blocks[j].active) continue;
          AtlasRect combined;
          if (!merge_rects(free_blocks[i].rect, free_blocks[j].rect, combined)) continue;

          const uint32_t new_bucket = bucket_index_for_edge(std::max(combined.w, combined.h));
          free_blocks[i].rect = combined;
          if (free_blocks[i].bucket_id != new_bucket) {
            free_blocks[i].bucket_id = new_bucket;
            buckets[new_bucket].free_block_ids.push_back(free_blocks[i].id);
          }
          free_blocks[j].active = false;
          merged_any = true;
          break;
        }
      }
    }
  }

  AtlasStatus place_rect_locked(const AtlasRect& rect, uint64_t tag, uint32_t bucket_id,
                                OccupiedBlockId* out_id, AtlasRect* out_rect,
                                AtlasUV* out_uv) {
    for (const AtlasOccupiedBlock& block : occupied_blocks) {
      if (block.active && rect.intersects(block.rect))
        return AtlasStatus::NoContiguousSpace;
    }

    std::vector<AtlasRect> leftover_rects;
    for (size_t index = 0; index < free_blocks.size(); ++index) {
      AtlasFreeBlock& free_block = free_blocks[index];
      if (!free_block.active || !rect.intersects(free_block.rect)) continue;
      free_block.active = false;
      subtract_free_rect(free_block.rect, rect, leftover_rects);
    }
    for (const AtlasRect& leftover : leftover_rects)
      add_free_block_locked(leftover);

    AtlasOccupiedBlock block;
    block.id = static_cast<OccupiedBlockId>(occupied_blocks.size());
    block.bucket_id = bucket_id;
    block.rect = rect;
    block.uv = make_uv(rect, width_, height_);
    block.tag = tag;
    block.generation = generation_;
    block.active = true;
    occupied_blocks.push_back(block);
    buckets[bucket_id].occupied_block_ids.push_back(block.id);

    if (out_id != nullptr) *out_id = block.id;
    if (out_rect != nullptr) *out_rect = block.rect;
    if (out_uv != nullptr) *out_uv = block.uv;
    return AtlasStatus::Success;
  }

  AtlasStatus build_defrag_plan_locked(DefragPlan& plan,
                                       const AtlasDefragOptions& options) const {
    plan = DefragPlan{};
    if (!valid()) return plan.status = AtlasStatus::InvalidArgument;

    const bool has_reserve = options.reserve_width != 0 || options.reserve_height != 0;
    if (has_reserve && (options.reserve_width == 0 || options.reserve_height == 0))
      return plan.status = AtlasStatus::InvalidArgument;
    if (has_reserve && (options.reserve_width > width_ || options.reserve_height > height_))
      return plan.status = AtlasStatus::BlockTooLarge;

    const uint64_t atlas_area = static_cast<uint64_t>(width_) * height_;
    std::vector<OccupiedBlockId> order;
    order.reserve(occupied_blocks.size());
    uint64_t occupied_area = 0;

    for (OccupiedBlockId id = 0; id < occupied_blocks.size(); ++id) {
      const AtlasOccupiedBlock& block = occupied_blocks[id];
      if (!block.active) continue;
      if (!block.rect.is_valid()) return plan.status = AtlasStatus::InvalidArgument;
      if (block.rect.w > width_ || block.rect.h > height_ ||
          static_cast<uint64_t>(block.rect.x) + block.rect.w > width_ ||
          static_cast<uint64_t>(block.rect.y) + block.rect.h > height_) {
        return plan.status = AtlasStatus::BlockTooLarge;
      }
      occupied_area += block.rect.area();
      order.push_back(id);
    }

    if (occupied_area > atlas_area)
      return plan.status = AtlasStatus::DefragNotFeasible;

    std::sort(order.begin(), order.end(), [&](OccupiedBlockId lhs, OccupiedBlockId rhs) {
      const AtlasOccupiedBlock& left = occupied_blocks[lhs];
      const AtlasOccupiedBlock& right = occupied_blocks[rhs];
      if (left.rect.h != right.rect.h) return left.rect.h > right.rect.h;
      if (left.rect.w != right.rect.w) return left.rect.w > right.rect.w;
      return lhs < rhs;
    });

    std::vector<AtlasRect> targets(occupied_blocks.size(), AtlasRect{});
    std::vector<ShelfInfo> shelves;
    std::vector<std::vector<PlacementInfo>> shelf_placements;
    shelves.reserve(order.size());
    shelf_placements.reserve(order.size());

    std::vector<PackRegion> regions;
    if (!has_reserve) {
      regions.push_back(PackRegion{AtlasRect{0, 0, width_, height_}});
    } else {
      const uint32_t top_height = height_ - options.reserve_height;
      regions.push_back(PackRegion{AtlasRect{0, 0, width_, top_height}});
      regions.push_back(PackRegion{
          AtlasRect{0, top_height, width_ - options.reserve_width, options.reserve_height}});
    }

    auto place_in_region = [&](OccupiedBlockId block_id, PackRegion& region) -> bool {
      const AtlasRect& rect = occupied_blocks[block_id].rect;
      if (rect.w > region.bounds.w || rect.h > region.bounds.h) return false;

      uint32_t next_x = region.x;
      uint32_t next_y = region.y;
      uint32_t next_shelf_height = region.shelf_height;
      bool starts_new_shelf = false;

      if (static_cast<uint64_t>(region.x) + rect.w > region.bounds.w) {
        const uint64_t wrap_y = static_cast<uint64_t>(region.y) + region.shelf_height;
        if (wrap_y + rect.h > region.bounds.h) return false;
        next_y = static_cast<uint32_t>(wrap_y);
        next_x = 0;
        next_shelf_height = 0;
        starts_new_shelf = true;
      } else {
        next_shelf_height = std::max(region.shelf_height, rect.h);
        if (static_cast<uint64_t>(region.y) + next_shelf_height > region.bounds.h)
          return false;
      }

      region.x = next_x;
      region.y = next_y;
      region.shelf_height = next_shelf_height;

      uint32_t shelf_index;
      if (starts_new_shelf || !region.has_shelf) {
        ShelfInfo shelf;
        shelf.y = region.bounds.y + region.y;
        shelf.height = region.shelf_height;
        shelf.end_x = region.bounds.x + region.x + rect.w;
        shelf.right = region.bounds.x + region.bounds.w;
        shelf.region_bottom = region.bounds.y + region.bounds.h;
        shelves.push_back(shelf);
        shelf_index = static_cast<uint32_t>(shelves.size() - 1);
        shelf_placements.emplace_back();
        region.current_shelf = shelf_index;
        region.has_shelf = true;
      } else {
        shelf_index = region.current_shelf;
        shelves[shelf_index].height = std::max(shelves[shelf_index].height, rect.h);
      }

      const AtlasRect target{
          region.bounds.x + region.x, region.bounds.y + region.y, rect.w, rect.h};
      targets[block_id] = target;
      shelf_placements[shelf_index].push_back(PlacementInfo{block_id, target, shelf_index});

      region.x += rect.w;
      shelves[shelf_index].end_x = region.bounds.x + region.x;
      return true;
    };

    for (OccupiedBlockId block_id : order) {
      bool placed = false;
      for (PackRegion& region : regions) {
        if (place_in_region(block_id, region)) {
          placed = true;
          break;
        }
      }
      if (!placed) return plan.status = AtlasStatus::DefragNotFeasible;
    }

    plan.remaps.reserve(order.size());
    for (OccupiedBlockId block_id : order) {
      const AtlasOccupiedBlock& old_block = occupied_blocks[block_id];
      const AtlasRect& new_rect = targets[block_id];
      AtlasRemap remap;
      remap.block_id = block_id;
      remap.old_rect = old_block.rect;
      remap.new_rect = new_rect;
      remap.old_uv = old_block.uv;
      remap.new_uv = make_uv(new_rect, width_, height_);
      remap.moved = old_block.rect != new_rect;
      plan.remaps.push_back(remap);
      plan.occupied_area += old_block.rect.area();
    }

    for (uint32_t shelf_index = 0; shelf_index < shelves.size(); ++shelf_index) {
      const ShelfInfo& shelf = shelves[shelf_index];
      for (const PlacementInfo& placement : shelf_placements[shelf_index]) {
        const AtlasRect& target = placement.target;
        if (target.h < shelf.height) {
          plan.free_rects.push_back(AtlasRect{
              target.x, target.y + target.h, target.w, shelf.height - target.h});
        }
      }
      if (shelf.end_x < shelf.right) {
        plan.free_rects.push_back(
            AtlasRect{shelf.end_x, shelf.y, shelf.right - shelf.end_x, shelf.height});
      }
    }

    for (const PackRegion& region : regions) {
      if (!region.has_shelf) {
        plan.free_rects.push_back(region.bounds);
        continue;
      }
      const ShelfInfo& last_shelf = shelves[region.current_shelf];
      const uint64_t bottom_y = static_cast<uint64_t>(last_shelf.y) + last_shelf.height;
      const uint64_t region_bottom = static_cast<uint64_t>(region.bounds.y) + region.bounds.h;
      if (bottom_y < region_bottom) {
        plan.free_rects.push_back(AtlasRect{
            region.bounds.x, static_cast<uint32_t>(bottom_y), region.bounds.w,
            static_cast<uint32_t>(region_bottom - bottom_y)});
      }
    }

    if (has_reserve) {
      plan.free_rects.push_back(AtlasRect{
          width_ - options.reserve_width, height_ - options.reserve_height,
          options.reserve_width, options.reserve_height});
    }

    uint64_t free_area = 0;
    uint32_t compact_width = 0;
    uint32_t compact_height = 0;
    for (const AtlasRect& free_rect : plan.free_rects) free_area += free_rect.area();
    for (const AtlasRemap& remap : plan.remaps) {
      compact_width = std::max(compact_width, remap.new_rect.x + remap.new_rect.w);
      compact_height = std::max(compact_height, remap.new_rect.y + remap.new_rect.h);
    }
    plan.free_area = free_area;
    plan.compact_width = compact_width;
    plan.compact_height = compact_height;
    plan.status = AtlasStatus::Success;
    return AtlasStatus::Success;
  }

  void commit_defrag_plan_locked(const DefragPlan& plan) {
    ++generation_;
    for (const AtlasRemap& remap : plan.remaps) {
      AtlasOccupiedBlock& block = occupied_blocks[remap.block_id];
      block.rect = remap.new_rect;
      block.uv = remap.new_uv;
      block.generation = generation_;
    }

    for (AtlasBucket& bucket : buckets) {
      bucket.free_block_ids.clear();
      bucket.occupied_block_ids.clear();
    }
    free_blocks.clear();

    for (const AtlasRect& free_rect : plan.free_rects)
      add_free_block_locked(free_rect);

    for (const AtlasOccupiedBlock& block : occupied_blocks) {
      if (block.active)
        buckets[block.bucket_id].occupied_block_ids.push_back(block.id);
    }
  }
};

} // namespace bl::atlas

#endif // BLEND2D_CORE_ATLAS_H_INCLUDED
