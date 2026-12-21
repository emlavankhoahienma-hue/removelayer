export const TRANSLATIONS = {
  vi: {
    pageTitle: 'RemoveLayer — Làm sạch ảnh trước khi chia sẻ',
    navHow: 'Cách hoạt động',
    navFaq: 'Hỏi đáp',
    navGithub: 'GitHub',
    heroTitle: 'Làm sạch ảnh trước khi chia sẻ',
    heroSub: 'Xóa thông tin ẩn trong file, giữ nguyên độ nét và màu gốc. Mọi thứ xử lý trực tiếp trên thiết bị của bạn.',
    presetHigh: 'Giữ nét nhất',
    presetBalanced: 'Cân bằng',
    presetStrong: 'Xử lý mạnh',
    presetDeep: 'Khử sâu',
    presetDescHigh: 'Ưu tiên giữ ảnh gần như y hệt bản gốc, phù hợp ảnh chụp độ phân giải cao.',
    presetDescBalanced: 'Cân bằng giữa chất lượng hiển thị sắc nét và mức làm sạch tín hiệu.',
    presetDescStrong: 'Tăng cường mức xử lý tín hiệu nhưng vẫn chặn lỗi bệt màu hay banding.',
    presetDescDeep: 'Thêm vi xoay ±0.45° giữ nguyên kích thước, khử DCT lệch lưới và lọc đa tầng (không bệt nét). Không cam kết vượt qua bộ dò đóng.',
    pickImages: 'Chọn ảnh',
    pickFolder: 'hoặc chọn cả thư mục',
    dropHint: 'Kéo thả một hoặc nhiều ảnh vào khung này',
    dropFormats: 'Hỗ trợ JPEG, PNG, WebP · Không tải ảnh lên máy chủ',
    fact1Title: '100% cục bộ',
    fact1Sub: 'Ảnh không rời khỏi thiết bị',
    fact2Title: 'Giữ màu & độ nét',
    fact2Sub: 'Bảo toàn ICC, DPI, nền trong suốt',
    fact3Title: 'An toàn file gốc',
    fact3Sub: 'Không ghi đè, lỗi tự trả về gốc',
    consentPrefix: 'Khi dùng RemoveLayer, bạn đồng ý với',
    consentAnd: 'và',
    linkTerms: 'Điều khoản sử dụng',
    linkPrivacy: 'Chính sách bảo mật',
    linkScope: 'Phạm vi xử lý',
    outputFolderLabel: 'Thư mục xuất',
    btnChange: 'Đổi',
    btnOpenFolder: 'Mở thư mục',
    selectedCount: (n) => `${n} ảnh đã chọn`,
    btnAddMore: 'Thêm ảnh',
    btnClear: 'Xóa hết',
    btnProcess: 'Xử lý ngay',
    btnProcessing: 'Đang xử lý...',
    btnDownloadAll: 'Tải tất cả (.zip)',
    btnZipping: 'Đang nén ZIP...',
    btnExportCsv: 'Tải báo cáo CSV',
    progressLabel: (i, total, name) => `Đang xử lý ${i}/${total}: ${name}`,
    progressParallel: (done, total, threads) => `Đang xử lý ${done}/${total} ảnh · ${threads} luồng`,
    btnManualSpot: 'Xóa điểm thủ công',
    btnManualSpotActive: 'Đang chọn điểm xóa (nhấn vào watermark)',
    manualSpotHint: 'Bật chế độ này nếu ảnh còn sót vết mờ trên nền trắng/phức tạp, rồi nhấn thẳng vào vị trí đó.',
    manualSpotWorking: 'Đang tẩy điểm đã chọn...',
    manualSpotDone: 'Đã tẩy điểm đã chọn (metadata vẫn sạch).',
    statusPending: 'Sẵn sàng',
    statusWorking: 'Đang xử lý',
    statusDone: 'Đã làm sạch',
    statusKept: 'Giữ ảnh gốc',
    statusError: 'Lỗi đọc file',
    hiddenTagsFound: (n) => n > 0 ? `Tìm thấy ${n} thông tin ẩn trong file` : 'Không có metadata ẩn',
    cleanedSummary: (removed, markRemoved) => {
      if (markRemoved && removed > 0) return `Đã xóa watermark góc & ${removed} thông tin ẩn · Giữ nguyên màu & kích thước`;
      if (markRemoved) return 'Đã xóa watermark góc · Giữ nguyên màu & kích thước';
      return removed > 0
        ? `Đã xóa ${removed} thông tin ẩn · Giữ nguyên màu & kích thước`
        : 'Đã làm sạch & kiểm định đạt chất lượng';
    },
    techCornerMark: 'Watermark góc',
    techCornerRemoved: (sz) => `Đã xóa tự động (${sz}×${sz})`,
    techCornerNone: 'Không phát hiện',
    keptSummary: 'Không đạt ngưỡng chất lượng nên đã giữ nguyên ảnh gốc để tránh giảm nét hoặc sai màu.',
    kept444Hint: 'Ảnh JPEG 4:4:4 này bị trình duyệt nén lại màu 4:2:0. Bạn có thể xuất sang PNG để giữ trọn màu.',
    btnRetryPng: 'Xuất dạng PNG giữ đủ màu',
    btnDownload: 'Tải ảnh',
    btnCompare: 'So sánh',
    btnViewMeta: 'Xem metadata',
    btnTechDetails: 'Chi tiết kỹ thuật',
    btnHideDetails: 'Thu gọn',
    btnDownloadJson: 'Tải JSON',
    metaBeforeTitle: 'Thông tin tìm thấy trong file gốc',
    metaColGroup: 'Nhóm',
    metaColKey: 'Trường',
    metaColVal: 'Giá trị',
    metaColAct: 'Xử lý',
    actRemove: 'Sẽ xóa',
    actPreserve: 'Giữ nguyên',
    metaEmpty: 'File này không chứa trường metadata hay provenance nào.',
    techSummaryMeta: 'Metadata (trước → sau)',
    techSummarySsim: 'Độ tương đồng (SSIM)',
    techSummaryColor: 'Sai lệch màu (ΔE2000)',
    techSummaryFlat: 'Vùng phẳng (ΔE / Banding)',
    techSummaryKeep: 'ICC / DPI / Kích thước',
    techYes: 'Giữ nguyên',
    techNo: 'Không',
    techFailedTitle: 'Tiêu chí không đạt ngưỡng',
    honestShort: 'Chỉ báo cáo số liệu đo thực tế (metadata trên file đích & chỉ số chất lượng ảnh). Không tuyên bố xác minh bộ dò watermark bên thứ ba.',
    compareTitle: 'So sánh trước và sau xử lý',
    compareLeft: 'Ảnh gốc',
    compareRight: 'Sau xử lý',
    howTitle: 'Gọn nhẹ trong 3 bước',
    howSub: 'Không cần đăng nhập, không tải ảnh lên mạng, tự kiểm tra lại trên chính file xuất ra.',
    step1Tag: 'Bước 1',
    step1Title: 'Chọn ảnh hoặc cả thư mục',
    step1Desc: 'Kéo thả một hoặc nhiều ảnh. Công cụ đọc sẵn thông tin EXIF, XMP, IPTC, C2PA đang ẩn trong file để bạn xem trước nếu cần.',
    step2Tag: 'Bước 2',
    step2Title: 'Tự điều chỉnh theo từng ảnh',
    step2Desc: 'Chuẩn hóa hướng ảnh, điều chỉnh tín hiệu pixel thích ứng theo vùng phẳng và chi tiết riêng của ảnh, đồng thời lọc sạch metadata sau khi xuất.',
    step3Tag: 'Bước 3',
    step3Title: 'Kiểm định tự động & tải về',
    step3Desc: 'Ảnh phải đạt ngưỡng độ nét và sai lệch màu (đo riêng cả vùng trời/nền trơn) mới được xuất. Nếu không đạt, công cụ giữ nguyên bản gốc.',
    faqTitle: 'Câu hỏi thường gặp',
    faq1Q: 'Ảnh của tôi có bị gửi lên máy chủ nào không?',
    faq1A: 'Không. Toàn bộ quá trình đọc thông tin file, xử lý và kiểm tra chất lượng đều chạy cục bộ ngay trên trình duyệt của bạn (hoặc trên máy cá nhân khi dùng bản Python). Không có dữ liệu ảnh nào được gửi ra ngoài.',
    faq2Q: 'Xử lý xong ảnh có bị mờ, bệt màu hay đổi kích thước không?',
    faq2A: 'Công cụ kiểm tra tự động độ tương đồng cấu trúc (SSIM), sai lệch màu CIEDE2000 toàn ảnh và đo riêng vùng phẳng để chặn banding. Hồ sơ màu ICC, DPI, kích thước pixel và nền trong suốt PNG đều được giữ lại.',
    faq3Q: 'Công cụ có cam kết xóa sạch 100% watermark ẩn không?',
    faq3A: 'Không. Các bộ nhận diện watermark của bên thứ ba không công khai nên không ai có thể tự xác minh thay họ. RemoveLayer chỉ báo cáo trung thực những gì đo được: metadata trên file đích đã sạch và các chỉ số chất lượng ảnh đạt ngưỡng.',
    faq4Q: 'Vì sao đôi khi một ảnh báo "Giữ ảnh gốc"?',
    faq4A: 'Nếu sau nhiều vòng tự điều chỉnh mà ảnh vẫn không đạt ngưỡng khắt khe của preset đã chọn (ví dụ ảnh JPEG 4:4:4 trên trình duyệt bị nén 4:2:0), công cụ ưu tiên không xuất ảnh lỗi và trả về bản gốc kèm tùy chọn xuất PNG.',
    footerNote: 'Công cụ làm sạch metadata và chuẩn hóa ảnh chạy cục bộ. Không lưu trữ ảnh, không ghi đè file gốc.',
    footerConsent: 'Sử dụng công cụ đồng nghĩa bạn đồng ý với Điều khoản sử dụng và Chính sách bảo mật.',
    langButton: 'Tiếng Việt',
    langSwitchTo: 'Switch to English',
    modalClose: 'Đóng',
    modalAgree: 'Tôi đồng ý',
    modalPrivacyTitle: 'Chính sách bảo mật',
    modalPrivacyHtml: `
      <p>RemoveLayer được thiết kế để xử lý hình ảnh hoàn toàn cục bộ trên thiết bị của người dùng.</p>
      <h3>1. Không tải ảnh lên máy chủ</h3>
      <p>Trên phiên bản web, toàn bộ thao tác đọc metadata, xử lý pixel và đo chất lượng diễn ra trong bộ nhớ trình duyệt. Ảnh và thông tin vị trí GPS/EXIF của bạn không bao giờ được truyền qua mạng.</p>
      <h3>2. Không thu thập dữ liệu cá nhân</h3>
      <p>Trang web không yêu cầu tài khoản, không dùng cookie quảng cáo và không theo dõi nội dung ảnh. Dữ liệu tạm được giải phóng ngay khi bạn xóa danh sách hoặc đóng tab.</p>
      <h3>3. Không ghi đè ảnh gốc</h3>
      <p>File đã xử lý luôn được xuất thành bản sao mới, file gốc trên máy bạn không bị sửa hay xóa.</p>
    `,
    modalTermsTitle: 'Điều khoản sử dụng',
    modalTermsHtml: `
      <p>Khi sử dụng RemoveLayer, bạn xác nhận đồng ý với các điều khoản sau:</p>
      <h3>1. Sử dụng hợp pháp</h3>
      <p>Bạn chỉ sử dụng công cụ đối với những hình ảnh thuộc quyền sở hữu hoặc được phép xử lý hợp pháp, và tự chịu trách nhiệm tuân thủ quy định bản quyền hiện hành.</p>
      <h3>2. Phạm vi cam kết</h3>
      <p>Công cụ cung cấp theo nguyên trạng. RemoveLayer chỉ báo cáo các thông số đo được thực tế trên file đích (metadata sạch, giữ ICC/DPI và đạt ngưỡng chất lượng ảnh).</p>
      <h3>3. Sao lưu dữ liệu</h3>
      <p>Hãy luôn giữ bản sao lưu riêng cho các tài liệu hình ảnh quan trọng trước khi chia sẻ hoặc lưu trữ lâu dài.</p>
    `,
    modalScopeTitle: 'Phạm vi đo đạc & giới hạn',
    modalScopeHtml: `
      <p>RemoveLayer chỉ báo cáo những gì công cụ thực sự đo được trên file xuất cuối cùng: toàn bộ các khối EXIF, XMP, IPTC, MakerNote, thumbnail, comment và manifest C2PA/JUMBF đã bị loại bỏ hay chưa, ICC/DPI có được giữ nguyên không, và các chỉ số chất lượng ảnh (SSIM, PSNR, CIEDE2000 toàn ảnh &amp; vùng phẳng, banding, viền mép, đường nối, chi tiết texture) có đạt ngưỡng hay không.</p>
      <p>Các bộ phát hiện watermark của bên thứ ba không công khai, do đó công cụ không thể và không tuyên bố xác minh việc loại bỏ hoàn toàn watermark.</p>
      <h3>Phát triển</h3>
      <p>Dev: <strong>VanKhoa</strong> · Mã nguồn mở trên <a href="https://github.com/emlavankhoahienma-hue/removelayer" target="_blank" rel="noopener">GitHub</a>.</p>
    `,
  },

  en: {
    pageTitle: 'RemoveLayer — Clean your images before sharing',
    navHow: 'How it works',
    navFaq: 'FAQ',
    navGithub: 'GitHub',
    heroTitle: 'Clean your images before sharing',
    heroSub: 'Strip hidden file metadata while keeping original clarity and color. Everything runs directly on your device.',
    presetHigh: 'Max Quality',
    presetBalanced: 'Balanced',
    presetStrong: 'Stronger',
    presetDeep: 'Deep',
    presetDescHigh: 'Strictest quality thresholds, virtually identical to the original image.',
    presetDescBalanced: 'Balanced between crisp visual fidelity and adaptive pixel conditioning.',
    presetDescStrong: 'Stronger pixel signal conditioning while still guarding against banding or color shift.',
    presetDescDeep: 'Adds imperceptible ±0.45° micro-geometry + shifted-DCT & multi-band conditioning without blurring. Does not guarantee bypassing closed detectors.',
    pickImages: 'Select images',
    pickFolder: 'or choose a folder',
    dropHint: 'Drag & drop one or multiple images here',
    dropFormats: 'Supports JPEG, PNG, WebP · Never uploads your files',
    fact1Title: '100% local',
    fact1Sub: 'Images never leave your device',
    fact2Title: 'True color & detail',
    fact2Sub: 'Preserves ICC, DPI, and alpha',
    fact3Title: 'Originals stay safe',
    fact3Sub: 'Never overwrites, safe fallback',
    consentPrefix: 'By using RemoveLayer, you agree to our',
    consentAnd: 'and',
    linkTerms: 'Terms of Service',
    linkPrivacy: 'Privacy Policy',
    linkScope: 'Scope & Limits',
    outputFolderLabel: 'Output folder',
    btnChange: 'Change',
    btnOpenFolder: 'Open folder',
    selectedCount: (n) => `${n} ${n === 1 ? 'image' : 'images'} selected`,
    btnAddMore: 'Add more',
    btnClear: 'Clear all',
    btnProcess: 'Clean now',
    btnProcessing: 'Processing...',
    btnDownloadAll: 'Download all (.zip)',
    btnZipping: 'Creating ZIP...',
    btnExportCsv: 'Export CSV',
    progressLabel: (i, total, name) => `Processing ${i}/${total}: ${name}`,
    progressParallel: (done, total, threads) => `Processing ${done}/${total} images · ${threads} threads`,
    btnManualSpot: 'Manual spot remove',
    btnManualSpotActive: 'Spot mode active (click watermark)',
    manualSpotHint: 'Toggle on if a faint mark remains on complex/white areas, then click directly on it.',
    manualSpotWorking: 'Cleaning selected spot...',
    manualSpotDone: 'Cleaned selected spot (metadata remains stripped).',
    statusPending: 'Ready',
    statusWorking: 'Processing',
    statusDone: 'Cleaned',
    statusKept: 'Kept original',
    statusError: 'Read error',
    hiddenTagsFound: (n) => n > 0 ? `${n} hidden metadata tags found` : 'No hidden metadata found',
    cleanedSummary: (removed, markRemoved) => {
      if (markRemoved && removed > 0) return `Corner watermark & ${removed} hidden tags removed · Color & size kept`;
      if (markRemoved) return 'Corner watermark removed · Color & size kept';
      return removed > 0
        ? `${removed} hidden tags removed · Color & size preserved`
        : 'Cleaned & passed quality checks';
    },
    techCornerMark: 'Corner watermark',
    techCornerRemoved: (sz) => `Auto-removed (${sz}×${sz})`,
    techCornerNone: 'Not detected',
    keptSummary: 'Did not pass quality thresholds, so the original image was returned untouched to prevent artifacts.',
    kept444Hint: 'Browser JPEG encoding uses 4:2:0 chroma on this 4:4:4 JPEG. Export as PNG to preserve full color fidelity.',
    btnRetryPng: 'Export lossless PNG',
    btnDownload: 'Download',
    btnCompare: 'Compare',
    btnViewMeta: 'View metadata',
    btnTechDetails: 'Technical report',
    btnHideDetails: 'Hide details',
    btnDownloadJson: 'Save JSON',
    metaBeforeTitle: 'Metadata found in original file',
    metaColGroup: 'Group',
    metaColKey: 'Field',
    metaColVal: 'Value',
    metaColAct: 'Action',
    actRemove: 'Remove',
    actPreserve: 'Keep',
    metaEmpty: 'No metadata or provenance fields were found in this file.',
    techSummaryMeta: 'Metadata (before → after)',
    techSummarySsim: 'Structural similarity (SSIM)',
    techSummaryColor: 'Color delta (ΔE2000)',
    techSummaryFlat: 'Flat region (ΔE / Banding)',
    techSummaryKeep: 'ICC / DPI / Size',
    techYes: 'Preserved',
    techNo: 'No',
    techFailedTitle: 'Thresholds not met',
    honestShort: 'Reports only measured facts (clean output metadata & objective quality scores). Does not claim verified removal against third-party watermark detectors.',
    compareTitle: 'Before & After comparison',
    compareLeft: 'Original',
    compareRight: 'Cleaned',
    howTitle: 'Simple 3-step workflow',
    howSub: 'No sign-in, no uploads, with automatic verification directly on the final output file.',
    step1Tag: 'Step 1',
    step1Title: 'Pick images or a folder',
    step1Desc: 'Drop one or multiple files. You can optionally preview every EXIF, XMP, IPTC, and C2PA record found before cleaning.',
    step2Tag: 'Step 2',
    step2Title: 'Adaptive local processing',
    step2Desc: 'Normalizes orientation, applies content-adaptive multi-scale pixel conditioning, strips post-encode container metadata, and keeps ICC + DPI.',
    step3Tag: 'Step 3',
    step3Title: 'Verified quality & download',
    step3Desc: 'Automatically checks SSIM, global & flat-region CIEDE2000, banding, borders, and seams. Returns the untouched original if thresholds are not met.',
    faqTitle: 'Frequently asked questions',
    faq1Q: 'Are my images uploaded to any server?',
    faq1A: 'No. Every inspection, pixel conditioning pass, and quality measurement runs locally in your browser (or locally on your computer in Python mode). Zero image bytes leave your device.',
    faq2Q: 'Will my photos lose sharpness, color profile, or transparency?',
    faq2A: 'RemoveLayer automatically enforces SSIM, global and flat-region CIEDE2000 color accuracy, and banding limits. ICC color profiles, DPI, dimensions, and PNG alpha transparency are preserved.',
    faq3Q: 'Does this guarantee 100% invisible watermark removal?',
    faq3A: 'No. Third-party watermark detectors are proprietary and cannot be independently verified. RemoveLayer only reports what it actually measures: clean output metadata and passing quality metrics.',
    faq4Q: 'Why does an image occasionally say "Kept original"?',
    faq4A: 'If adaptive adjustments cannot meet the chosen preset’s strict quality limits (such as a 4:4:4 JPEG under browser 4:2:0 encoding), RemoveLayer protects image quality by returning the untouched original and offering a lossless PNG option.',
    footerNote: 'Local image metadata cleaner and quality-verified prep tool. Zero uploads, originals untouched.',
    footerConsent: 'Using this tool indicates your agreement to our Terms of Service and Privacy Policy.',
    langButton: 'English',
    langSwitchTo: 'Chuyển sang Tiếng Việt',
    modalClose: 'Close',
    modalAgree: 'I agree',
    modalPrivacyTitle: 'Privacy Policy',
    modalPrivacyHtml: `
      <p>RemoveLayer is built for 100% local on-device image processing.</p>
      <h3>1. Zero server uploads</h3>
      <p>On the web app, all metadata inspection, pixel processing, and quality checks run locally in your browser memory. Your images, GPS coordinates, and EXIF tags are never sent over the network.</p>
      <h3>2. No tracking or accounts</h3>
      <p>No sign-up, no ad cookies, and no image telemetry. Temporary buffers are cleared as soon as you clear the list or close the tab.</p>
      <h3>3. Originals remain untouched</h3>
      <p>Processed files are always created as clean copies; your original files are never overwritten or deleted.</p>
    `,
    modalTermsTitle: 'Terms of Service',
    modalTermsHtml: `
      <p>By using RemoveLayer, you agree to the following terms:</p>
      <h3>1. Lawful use</h3>
      <p>You are responsible for ensuring you own or have permission to process your images and comply with applicable laws and copyright rules.</p>
      <h3>2. Honest measurement scope</h3>
      <p>The tool is provided as-is. RemoveLayer only verifies what it directly measures on the final file (clean metadata, preserved ICC/DPI, and passing quality metrics).</p>
      <h3>3. Keep backups</h3>
      <p>Always keep independent backups of important media assets.</p>
    `,
    modalScopeTitle: 'Scope & Technical Limits',
    modalScopeHtml: `
      <p>RemoveLayer reports only objective measurements on the final output file: whether EXIF, XMP, IPTC, MakerNote, thumbnail, comments, and C2PA/JUMBF manifests are removed, whether ICC/DPI are preserved, and whether SSIM, PSNR, global &amp; flat-region CIEDE2000, banding, border, seam, and texture detail metrics pass.</p>
      <p>Third-party watermark detectors are not public; therefore, this tool cannot and does not claim verified complete watermark removal.</p>
      <h3>Developer</h3>
      <p>Dev: <strong>VanKhoa</strong> · Source code on <a href="https://github.com/emlavankhoahienma-hue/removelayer" target="_blank" rel="noopener">GitHub</a>.</p>
    `,
  },
};
