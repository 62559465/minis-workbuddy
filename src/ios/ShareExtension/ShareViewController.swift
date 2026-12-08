import UIKit

/// The Share Extension's principal view controller.
///
/// It has no UI of its own: it reads what was shared, hands it to the app
/// through the App Group, opens the app and ends the request.
///
/// [T-share-one-link] The request is ended exactly once, on every path, and
/// within a bounded time:
///   - nothing usable was shared      → cancelRequest, the app is not opened
///   - content saved                  → open the app, then completeRequest
///   - a provider never returns       → after `processingLimit` go on with
///                                      what was loaded, or cancel
///   - the open never reports back    → complete anyway after `openGrace`
/// Before, a fast share ended the request twice (once when processing
/// finished and again from viewDidAppear), and a provider that never returned
/// left an invisible view over the host app with nothing to end it.
class ShareViewController: UIViewController {

    /// Longest time spent loading the shared items.
    private static let processingLimit: TimeInterval = 8
    /// Longest wait for the app-open to report back before completing anyway.
    private static let openGrace: TimeInterval = 1.5

    /// Set by `finish`; every later call is ignored.
    private var finished = false

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .clear
        NSLog("[ShareExt] viewDidLoad — starting processing")

        Task { @MainActor in
            let vm = ShareViewModel()
            let items = (extensionContext?.inputItems as? [NSExtensionItem]) ?? []
            NSLog("[ShareExt] inputItems count: %d", items.count)

            let timedOut = await processWithLimit(vm, items)
            if timedOut {
                NSLog("[ShareExt] processing exceeded %.0fs — continuing with what was loaded", Self.processingLimit)
                vm.finalizeItems()
            }

            let saved = vm.save()
            NSLog("[ShareExt] save() returned: %@ (%d items)", saved ? "true" : "false", vm.itemCount)

            switch ShareItemRules.finish(savedItemCount: saved ? vm.itemCount : 0) {
            case .cancel:
                finish(.cancel)
            case .openAppThenComplete:
                // Complete when the open reports back, or after a short grace
                // period if it never does. `finish` takes the first of the two.
                openHostApp { [weak self] in self?.finish(.openAppThenComplete) }
                try? await Task.sleep(nanoseconds: UInt64(Self.openGrace * 1_000_000_000))
                finish(.openAppThenComplete)
            }
        }
    }

    /// Runs the item processing, giving up waiting after `processingLimit`.
    /// Returns true when the limit was hit. The load that is still suspended
    /// is left alone: the extension process ends with the request.
    private func processWithLimit(_ vm: ShareViewModel, _ items: [NSExtensionItem]) async -> Bool {
        await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
            var resumed = false   // main actor only
            Task { @MainActor in
                await vm.processExtensionItems(items)
                guard !resumed else { return }
                resumed = true
                continuation.resume(returning: false)
            }
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: UInt64(Self.processingLimit * 1_000_000_000))
                guard !resumed else { return }
                resumed = true
                continuation.resume(returning: true)
            }
        }
    }

    /// The only place the request is ended.
    private func finish(_ how: ShareItemRules.Finish) {
        guard !finished else { return }
        finished = true
        switch how {
        case .cancel:
            NSLog("[ShareExt] nothing to hand over — cancelling request")
            extensionContext?.cancelRequest(withError: NSError(
                domain: "com.openminis.app.ShareExtension", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Nothing in this share could be read."]))
        case .openAppThenComplete:
            NSLog("[ShareExt] completing request")
            extensionContext?.completeRequest(returningItems: [], completionHandler: nil)
        }
    }

    // MARK: - Redirect to main app

    /// Opens `minis://share` by finding the UIApplication proxy the system
    /// places in the responder chain.
    ///
    /// CRITICAL: `openURL(_:)` / `perform(openURL:)` is a NO-OP when the app is
    /// built with the iOS 18+ SDK — even when running on iOS 17. This build uses
    /// the iOS 26.5 SDK, so the two previous fixes (both based on that selector)
    /// never reached the host app. Use the URL-context based
    /// `open(_:options:completionHandler:)` API instead: it works on every
    /// supported iOS version and is not deprecated.
    private func openHostApp(_ done: @escaping () -> Void) {
        SharedContainerStore.appendShareDiag("openHostApp entered")
        guard let url = URL(string: "minis://share") else {
            SharedContainerStore.appendShareDiag("ERROR: failed to create minis://share URL")
            NSLog("[ShareExt] ERROR: Failed to create minis://share URL")
            done()
            return
        }

        // Strategy 1: find the UIApplication proxy and use the modern API.
        var responder: UIResponder? = self
        var chain: [String] = []
        while let candidate = responder {
            chain.append(String(describing: type(of: candidate)))
            if let application = candidate as? UIApplication {
                SharedContainerStore.appendShareDiag("Found UIApplication in chain \(chain); calling open(_:options:)")
                NSLog("[ShareExt] Found UIApplication, opening minis://share via open(_:options:)")
                application.open(url, options: [:]) { success in
                    SharedContainerStore.appendShareDiag("open(_:options:) reported success=\(success)")
                    NSLog("[ShareExt] open reported: %@", success ? "true" : "false")
                    DispatchQueue.main.async { done() }
                }
                return
            }
            responder = candidate.next
        }
        SharedContainerStore.appendShareDiag("No UIApplication in responder chain: \(chain.joined(separator: " -> "))")

        // Strategy 2: last resort for builds/chains that only expose an
        // openURL:-capable proxy. This may be a no-op with the new SDK, but it
        // is harmless and keeps older toolchains working.
        let selectorOpenURL = sel_registerName("openURL:")
        var fallback: UIResponder? = self
        while let candidate = fallback {
            if candidate.responds(to: selectorOpenURL) {
                SharedContainerStore.appendShareDiag("Fallback: performing openURL: on \(type(of: candidate))")
                NSLog("[ShareExt] Fallback: perform openURL: on %@", String(describing: type(of: candidate)))
                candidate.perform(selectorOpenURL, with: url)
                done()
                return
            }
            fallback = candidate.next
        }

        // No opener found. The share is still saved in the App Group container;
        // the main app picks it up on foreground/launch via
        // ShareCoordinator.checkForPendingShare().
        SharedContainerStore.appendShareDiag("WARNING: no app opener found; share buffered only")
        NSLog("[ShareExt] WARNING: no app opener found; share buffered, app will pick it up on foreground/launch")
        done()
    }
}
