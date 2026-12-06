package io.github.alleninstitute.warpsz;

/** A warpsz encode or decode failed: bad configuration, shape, buffer, or corrupt data. */
public class WarpSZException extends RuntimeException {
  private static final long serialVersionUID = 1L;

  public WarpSZException(String message) {
    super(message);
  }
}
