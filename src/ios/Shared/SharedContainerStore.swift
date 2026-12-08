import Foundation

/// Reads and writes PendingShare data to the App Group shared container.
/// Compiled into both the main app target and the Share Extension target.
enum SharedContainerStore {
    static let appGroupID = "group.com.openminis.app"

    private static let pendingShareKey = "pendingShare"

    static var sharedDefaults: UserDefaults? {
        UserDefaults(suiteName: appGroupID)
    }

    /// The App Group container, or a sandbox fallback when it is unavailable.
    ///
    /// [T-unsigned-install-appgroup-crash] A build with `CODE_SIGNING_ALLOWED=NO`
    /// (unsigned, e.g. installed through TrollStore) carries no entitlements, so
    /// `containerURL(forSecurityApplicationGroupIdentifier:)` returns nil. The
    /// old code force-unwrapped that result and the app trapped during
    /// `MinisApp.init()` → `SoulStore.refreshCache()`, crashing on every launch.
    /// Everything under this root is user data, so falling back to Application
    /// Support keeps the app usable; the FileProvider extension simply stays
    /// inert because it cannot see the same container without the entitlement.
    static let appGroupContainer: URL = {
        let fm = FileManager.default
        if let container = fm.containerURL(forSecurityApplicationGroupIdentifier: appGroupID) {
            return container
        }
        // NSLog (not AppLogger): this file is also compiled into the Share
        // Extension target, which does not link AppLogger.
        NSLog("[Minis] App Group container unavailable (no entitlement); using sandbox fallback")
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let url = base.appendingPathComponent("AppGroupFallback", isDirectory: true)
        try? fm.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    /// One-time migration for installs that previously ran without the App Group
    /// entitlement (sandbox fallback) and now have a real container. Moves the
    /// fallback payload into the App Group so chats / shared files are not lost.
    /// Safe to call on every launch: it no-ops when there is nothing to move.
    static func migrateSandboxFallbackIfNeeded() {
        let fm = FileManager.default
        guard let container = fm.containerURL(forSecurityApplicationGroupIdentifier: appGroupID) else { return }
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let legacy = base.appendingPathComponent("AppGroupFallback", isDirectory: true)
        guard fm.fileExists(atPath: legacy.path) else { return }
        for name in ["MinisFileProvider", "MinisConfig"] {
            let src = legacy.appendingPathComponent(name, isDirectory: true)
            let dst = container.appendingPathComponent(name, isDirectory: true)
            guard fm.fileExists(atPath: src.path) else { continue }
            if !fm.fileExists(atPath: dst.path) {
                try? fm.moveItem(at: src, to: dst)
                continue
            }
            if let items = try? fm.contentsOfDirectory(at: src, includingPropertiesForKeys: nil) {
                for item in items {
                    let target = dst.appendingPathComponent(item.lastPathComponent)
                    if !fm.fileExists(atPath: target.path) {
                        try? fm.moveItem(at: item, to: target)
                    }
                }
            }
            try? fm.removeItem(at: src)
        }
        try? fm.removeItem(at: legacy)
        NSLog("[Minis] migrated sandbox fallback into the App Group container")
    }

    /// Directory in the shared container for transferring attachment files.
    static var sharedFileDirectory: URL? {
        FileManager.default
            .containerURL(forSecurityApplicationGroupIdentifier: appGroupID)?
            .appendingPathComponent("ShareExtension", isDirectory: true)
    }

    /// Append a one-line diagnostic from the Share Extension into a file in the
    /// shared container. The extension is a separate process whose NSLog does
    /// NOT reach the main app's log file, so this is the only reliable way to
    /// learn what openHostApp actually did. Read back on next foreground.
    static func appendShareDiag(_ line: String) {
        guard let dir = sharedFileDirectory else { return }
        let fm = FileManager.default
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent("share-diag.log")
        let ts = ISO8601DateFormatter().string(from: Date())
        let text = "[\(ts)] \(line)\n"
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            if let data = text.data(using: .utf8) { try? handle.write(contentsOf: data) }
            try? handle.close()
        } else {
            try? text.write(to: url, atomically: true, encoding: .utf8)
        }
    }

    // MARK: - Write (called by Share Extension)

    static func savePendingShare(_ share: PendingShare) {
        guard let defaults = sharedDefaults else { return }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(share) {
            defaults.set(data, forKey: pendingShareKey)
            defaults.synchronize()
        }
    }

    // MARK: - Read & Consume (called by main app)

    static func loadPendingShare() -> PendingShare? {
        guard let defaults = sharedDefaults,
              let data = defaults.data(forKey: pendingShareKey) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(PendingShare.self, from: data)
    }

    static func clearPendingShare() {
        sharedDefaults?.removeObject(forKey: pendingShareKey)
        sharedDefaults?.synchronize()
    }

    /// Remove all files from the shared transfer directory.
    static func cleanSharedFiles() {
        guard let dir = sharedFileDirectory else { return }
        let fm = FileManager.default
        if let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            for file in files {
                try? fm.removeItem(at: file)
            }
        }
    }
}
