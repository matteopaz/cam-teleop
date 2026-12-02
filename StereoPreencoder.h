// Padding bytes have no image content and can differ between camera buffer pools.
static BOOL samePlanePixels(CVPixelBufferRef source,CVPixelBufferRef confirmed,int plane) {
    size_t width=CVPixelBufferGetWidthOfPlane(source,plane);
    size_t rows=CVPixelBufferGetHeightOfPlane(source,plane);
    if (width!=CVPixelBufferGetWidthOfPlane(confirmed,plane) ||
        rows!=CVPixelBufferGetHeightOfPlane(confirmed,plane)) return NO;
    size_t bytesPerRow=width*(plane==0 ? 1 : 2);
    size_t sourceStride=CVPixelBufferGetBytesPerRowOfPlane(source,plane);
    size_t confirmedStride=CVPixelBufferGetBytesPerRowOfPlane(confirmed,plane);
    const uint8_t *left=CVPixelBufferGetBaseAddressOfPlane(source,plane);
    const uint8_t *right=CVPixelBufferGetBaseAddressOfPlane(confirmed,plane);
    if (!left || !right || bytesPerRow>sourceStride || bytesPerRow>confirmedStride) return NO;
    if (sourceStride==bytesPerRow && confirmedStride==bytesPerRow) return memcmp(left,right,bytesPerRow*rows)==0;
    for (size_t row=0;row<rows;row++) {
        if (memcmp(left,right,bytesPerRow)!=0) return NO;
        left+=sourceStride;
        right+=confirmedStride;
    }
    return YES;
}

static BOOL sameNV12Image(CVPixelBufferRef source,CVPixelBufferRef confirmed) {
    if (source==confirmed) return YES;
    if (CVPixelBufferGetPixelFormatType(source)!=CVPixelBufferGetPixelFormatType(confirmed) ||
        CVPixelBufferGetWidth(source)!=CVPixelBufferGetWidth(confirmed) ||
        CVPixelBufferGetHeight(source)!=CVPixelBufferGetHeight(confirmed) ||
        CVPixelBufferGetPlaneCount(source)!=2 || CVPixelBufferGetPlaneCount(confirmed)!=2) return NO;
    const CFStringRef colorKeys[]={kCVImageBufferColorPrimariesKey,kCVImageBufferTransferFunctionKey,kCVImageBufferYCbCrMatrixKey};
    for (size_t i=0;i<sizeof(colorKeys)/sizeof(colorKeys[0]);i++) {
        CFTypeRef a=CVBufferCopyAttachment(source,colorKeys[i],NULL);
        CFTypeRef b=CVBufferCopyAttachment(confirmed,colorKeys[i],NULL);
        BOOL equal=a==b || (a && b && CFEqual(a,b));
        if (a) CFRelease(a);
        if (b) CFRelease(b);
        if (!equal) return NO;
    }
    if (CVPixelBufferLockBaseAddress(source,kCVPixelBufferLock_ReadOnly)!=kCVReturnSuccess) return NO;
    BOOL matches=NO;
    if (CVPixelBufferLockBaseAddress(confirmed,kCVPixelBufferLock_ReadOnly)==kCVReturnSuccess) {
        matches=samePlanePixels(source,confirmed,0) && samePlanePixels(source,confirmed,1);
        CVPixelBufferUnlockBaseAddress(confirmed,kCVPixelBufferLock_ReadOnly);
    }
    CVPixelBufferUnlockBaseAddress(source,kCVPixelBufferLock_ReadOnly);
    return matches;
}

// This optional output observes each constituent before the synchronizer's callback.
// All cache operations run on the same capture queue as that synchronizer.
@interface StereoPreencoder : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate> {
    dispatch_queue_t compression;
    NSArray<AVCaptureVideoDataOutput *> *outputs;
    NSMutableArray<EncodedEye *> *cache[2];
    VTCompressionSessionRef encoders[2];
    uint64_t serials[2];
    BOOL enabled[2], needKey[2];
    unsigned misses[2];
    double retryAt[2];
}
- (instancetype)initWithSession:(AVCaptureMultiCamSession *)session
                       original:(NSArray<AVCaptureVideoDataOutput *> *)original
                     dimensions:(CMVideoDimensions)dims
                            fps:(NSNumber *)fps queue:(dispatch_queue_t)queue;
- (void)setConnected:(BOOL)connected;
- (void)detachFromSession:(AVCaptureMultiCamSession *)session;
- (EncodedEye *)takeEye:(NSUInteger)i at:(CMTime)pts;
- (void)didUseEarlyMask:(unsigned)mask;
@end

@implementation StereoPreencoder
- (instancetype)initWithSession:(AVCaptureMultiCamSession *)session
                       original:(NSArray<AVCaptureVideoDataOutput *> *)original
                     dimensions:(CMVideoDimensions)dims
                            fps:(NSNumber *)fps queue:(dispatch_queue_t)queue {
    if (!(self=[super init])) return nil;
    NSMutableArray *added=[NSMutableArray new];
    compression=dispatch_queue_create("stereo.prepare",DISPATCH_QUEUE_SERIAL);
    for (int i=0;i<2;i++) {
        AVCaptureVideoDataOutput *tap=[AVCaptureVideoDataOutput new];
        tap.alwaysDiscardsLateVideoFrames=YES;
        tap.automaticallyConfiguresOutputBufferDimensions=NO;
        tap.deliversPreviewSizedOutputBuffers=NO;
        if (![session canAddOutput:tap]) break;
        [session addOutputWithNoConnections:tap];
        [added addObject:tap];
        AVCaptureConnection *originalConnection=[original[i] connectionWithMediaType:AVMediaTypeVideo];
        AVCaptureConnection *connection=[AVCaptureConnection connectionWithInputPorts:originalConnection.inputPorts output:tap];
        if (![session canAddConnection:connection]) break;
        [session addConnection:connection];
        NSNumber *format=original[i].videoSettings[(id)kCVPixelBufferPixelFormatTypeKey];
        if (![tap.availableVideoCVPixelFormatTypes containsObject:format]) break;
        tap.videoSettings=@{(id)kCVPixelBufferPixelFormatTypeKey:format};
        if (connection.isVideoStabilizationSupported) connection.preferredVideoStabilizationMode=AVCaptureVideoStabilizationModeOff;
        if (connection.cameraIntrinsicMatrixDeliverySupported) connection.cameraIntrinsicMatrixDeliveryEnabled=YES;
        encoders[i]=makeEncoder(dims.width,dims.height,fps);
        if (!encoders[i]) break;
        cache[i]=[NSMutableArray new];
    }
    BOOL supported=encoders[0] && encoders[1] && session.hardwareCost<=1;
    if (!supported) {
        for (AVCaptureOutput *output in added) [session removeOutput:output];
        return nil;
    }
    outputs=[added copy];
    for (AVCaptureVideoDataOutput *output in outputs) [output setSampleBufferDelegate:self queue:queue];
    return self;
}
- (void)detachFromSession:(AVCaptureMultiCamSession *)session {
    [self setConnected:NO];
    [session beginConfiguration];
    for (AVCaptureVideoDataOutput *output in outputs) {
        [output setSampleBufferDelegate:nil queue:NULL];
        [session removeOutput:output];
    }
    [session commitConfiguration];
    outputs=nil;
}
- (void)dealloc {
    // Drain submissions before invalidating a session during fallback.
    if (compression) dispatch_sync(compression, ^{});
    for (int i=0;i<2;i++) if (encoders[i]) {
        VTCompressionSessionInvalidate(encoders[i]);
        CFRelease(encoders[i]);
    }
}
- (void)setConnected:(BOOL)connected {
    for (int i=0;i<2;i++) {
        [cache[i] removeAllObjects];
        enabled[i]=connected;
        retryAt[i]=0;
        needKey[i]=YES;
        misses[i]=0;
    }
}
- (void)didUseEarlyMask:(unsigned)mask {
    double now=encoderNow();
    for (int i=0;i<2;i++) {
        if (!enabled[i]) {
            if (retryAt[i] && now>=retryAt[i]) {
                enabled[i]=YES;
                needKey[i]=YES;
                misses[i]=0;
                retryAt[i]=0;
            }
            continue;
        }
        if (mask & (1u<<i)) misses[i]=0;
        else {
            needKey[i]=YES;
            // A transient late tap can recover with a fresh keyframe after the cooldown.
            if (++misses[i]>=30) {
                enabled[i]=NO;
                retryAt[i]=now+5.;
                [cache[i] removeAllObjects];
            }
        }
    }
}
- (void)captureOutput:(AVCaptureOutput *)output didOutputSampleBuffer:(CMSampleBufferRef)sample
       fromConnection:(AVCaptureConnection *)connection {
    if (!outputs) return;
    NSUInteger i=[outputs indexOfObjectIdenticalTo:(AVCaptureVideoDataOutput *)output];
    if (i>=2 || !enabled[i]) return;
    CVPixelBufferRef image=CMSampleBufferGetImageBuffer(sample);
    CMTime pts=CMSampleBufferGetPresentationTimeStamp(sample);
    if (!image || !CMTIME_IS_NUMERIC(pts)) return;
    NSMutableArray<EncodedEye *> *frames=cache[i];
    if (frames.count>=3) {
        if (dispatch_group_wait(frames.firstObject.completion,DISPATCH_TIME_NOW)) return;
        [frames removeObjectAtIndex:0];
    }
    EncodedEye *eye=encodeEye(encoders[i],image,pts,needKey[i],compression);
    needKey[i]=NO;
    eye.serial=++serials[i];
    eye.source=(__bridge id)image;
    [frames addObject:eye];
}
- (EncodedEye *)takeEye:(NSUInteger)i at:(CMTime)pts {
    NSMutableArray<EncodedEye *> *frames=cache[i];
    while (frames.count) {
        EncodedEye *eye=frames.firstObject;
        int order=CMTimeCompare(eye.pts,pts);
        if (order>0) break;
        [frames removeObjectAtIndex:0];
        if (order==0) {
            return eye;
        }
    }
    return nil;
}
@end
