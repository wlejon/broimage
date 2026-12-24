#pragma once
// Internal: work on several threads.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace broimage::detail {

inline std::size_t threads_for(std::size_t pieces) {
    return std::min<std::size_t>({pieces, std::max(1u, std::thread::hardware_concurrency()), 16});
}

/// work(i) for every i under `count`, begun in order, on as many threads as there are (or `most`).
template <class Work>
void on_threads(std::size_t count, Work work, std::size_t most = 16) {
    std::atomic<std::size_t> next{0};
    const auto run = [&] { for (std::size_t i; (i = next.fetch_add(1)) < count;) work(i); };
    std::vector<std::thread> others;
    const std::size_t threads = std::min(threads_for(count), most);
    others.reserve(threads);
    try {
        for (std::size_t i = 1; i < threads; ++i) others.emplace_back(run);
    } catch (const std::system_error&) {}  // no more to be had: those there are do it all
    run();
    for (auto& t : others) t.join();
}

/// How far a thread has come, for one that follows behind it.
class Progress {
public:
    void reach(int n) {
        { std::lock_guard lock(m_); at_ = n; }
        moved_.notify_all();
    }
    void give_up() {
        { std::lock_guard lock(m_); gone_ = true; }
        moved_.notify_all();
    }
    /// Until `n` is reached. False when it never will be.
    bool wait(int n) {
        std::unique_lock lock(m_);
        moved_.wait(lock, [&] { return at_ >= n || gone_; });
        return at_ >= n && !gone_;
    }

private:
    std::mutex m_;
    std::condition_variable moved_;
    int at_ = 0;
    bool gone_ = false;
};

} // namespace broimage::detail
